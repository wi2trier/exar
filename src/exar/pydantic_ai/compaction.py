"""Overflow-triggered, prefix-cache-preserving compaction of pydantic-ai histories.

`SummaryCompaction` is a `compact_history` hook of pydantic-ai, which compacts a request
the context window refused before sending it to the same model once more, and compacts on request,
such as for `Agent.compact_history`.
The summary is asked for as one more turn of the conversation it summarizes,
with the instructions, tools, settings, and model of the conversation's own request,
so everything ahead of the prompt is the block the provider just cached and only the prompt is prefilled.
The tools stay declared, since withdrawing them would change the cached block,
and a model that calls one anyway is asked again with them withheld.
A transcript under other instructions, as `SummarizingCompaction` of pydantic-ai-harness renders,
shares nothing with the cache and pays a full prefill of a nearly full window.

Compaction runs only after the provider refused a request or on request, never on a forecast,
since the window and its reserve are not reliably known for self-hosted endpoints.
The overflows of llama.cpp and SGLang, which pydantic-ai does not recognize, are raised as
`ModelContextWindowExceededError` for it to compact.
The continuation is the larger request, so room is made by dropping messages from the tail,
which keeps the cached head.
Where to cut comes from `ModelResponse.usage`, the largest request the endpoint accepted being a floor
on its window, so no tokenizer or configured window is needed.
A cut lands only where every tool call is answered, since providers reject a history ending on an open one.
A refused summary sheds its output cap plus a prompt reserve and asks again.

The summary is a request holding one provider-less `CompactionPart` ahead of the messages kept as they were,
and pydantic-ai announces it with its `CompactionStartEvent` and `CompactionEndEvent`.
A run replaces its history with the compacted one, while its `conversation` keeps every message,
in which `place_compactions` moves each summary right after the messages it summarized.
Adapters that ignore compaction boundaries, such as `OpenAIChatModel` for vLLM, llama.cpp, and SGLang,
replay the whole history of a later run, so `CompactionWindow` sends only the window from the latest summary on.
It is a workaround until pydantic-ai issue #7289 is resolved.
"""

import asyncio
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterable,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, override

from pydantic_ai import RunContext
from pydantic_ai.capabilities import (
    TRANSIENT_MODEL_ERRORS,
    AbstractCapability,
    CompactionModelRequest,
    CompactionRequest,
    CompactionResult,
)
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    OutputTokenLimitExceeded,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    CompactionPart,
    CompactionRecord,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    RetryFeedbackPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    post_compaction_window,
)
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.usage import RequestUsage

from .notes import Render, ToolNote

__all__ = [
    "COMPACTION",
    "COMPACT_PROMPT",
    "CompactionWindow",
    "Overflow",
    "SummaryCompaction",
    "SummaryRetries",
    "compaction_cut",
    "compaction_window",
    "is_compaction",
    "is_context_overflow",
    "place_compactions",
]

# Section structure adapted from pi-mono (MIT), https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/src/core/compaction/compaction.ts
COMPACT_PROMPT = """\
Summarize the conversation as a handover note for continuing the work in a fresh context.

Use this exact structure, keeping every heading even where a section is empty:

## Goal
[What the user is trying to accomplish, in one or two sentences.]

## Constraints and decisions
- [Preferences, requirements, and choices made, each with its reason, otherwise "(none)"]

## Progress
### Done
- [Finished work and established findings, otherwise "(none)"]
### In progress
- [Work underway or partially applied, otherwise "(none)"]
### Blocked
- [Blockers, failures, and unknowns, otherwise "(none)"]

## Files
- [Full path or name: why it matters, otherwise "(none)"]

## Next steps
1. [The immediate concrete action, otherwise "(none)"]

Keep every section to terse bullets rather than prose, and reproduce paths, quoted passages, names, and figures exactly as they appeared.
Answer from the conversation above alone, and do not call any tools.
Return only the summary, with no commentary around it."""
"""The request appended to the conversation as its last user turn.

Bounded by structure rather than a word count, which would make the model drop sections.
Its closing sentences keep the model from calling the tools that stay declared.
Write it in the language of the conversation, or the continuation switches language.
"""

SUMMARY_MAX_TOKENS = 8192
PROMPT_RESERVE_TOKENS = 1024
"""What a refused summary sheds on top of its output cap, covering the prompt and counting drift."""
MAX_ATTEMPTS = 3
"""Prefixes to offer before giving up, more would mean the reported counts bear no relation to the provider's."""
COMPACTION = "compaction"
"""The handler a summary is recorded under, on `CompactionRecord.handler`."""

type Overflow = Callable[[Exception, Sequence[ModelMessage]], bool]
"""Whether an error of a request, with the messages it ended on, means the request did not fit."""

# llama.cpp rejects an oversized prompt with this error type.
LLAMACPP_OVERFLOW_TYPE = "exceed_context_size_error"
# SGLang's wordings, whose 400 body carries no stable identifier,
# the second is the KV pool bound below the context length.
SGLANG_OVERFLOW_PHRASES = (
    "the model's context length",
    "exceeds the maximum allowed length",
)


def _is_server_overflow(error: Exception, /) -> bool:
    """Whether an error is an overflow of llama.cpp or SGLang, which pydantic-ai does not recognize."""
    match error:
        case ModelHTTPError(status_code=400, provider_error_type=kind, body=body):
            return kind == LLAMACPP_OVERFLOW_TYPE or any(
                phrase in str(body) for phrase in SGLANG_OVERFLOW_PHRASES
            )
        case _:
            return False


def is_context_overflow(error: Exception, messages: Sequence[ModelMessage], /) -> bool:
    """Whether an error of pydantic-ai, with the messages its run ended on, means the request did not fit the context window.

    The overflows of llama.cpp and SGLang count, which pydantic-ai does not recognize.
    An exceeded output limit counts only where the window left no room for output,
    which an endpoint answers with a response cut for length before it generated anything,
    while a response that thought, wrote, or called a tool spent its cap instead.

    Examples:
        >>> from pydantic_ai.messages import ThinkingPart
        >>> is_context_overflow(ModelContextWindowExceededError("m", "too long"), []), is_context_overflow(ValueError(), [])
        (True, False)
        >>> is_context_overflow(ModelHTTPError(400, "m", provider_error_type=LLAMACPP_OVERFLOW_TYPE), [])
        True
        >>> cut = OutputTokenLimitExceeded("cut")
        >>> is_context_overflow(cut, [ModelResponse(parts=[], finish_reason="length")])
        True
        >>> is_context_overflow(cut, [ModelResponse(parts=[ThinkingPart("hm")], finish_reason="length")])
        False
    """
    match error, messages:
        case ModelContextWindowExceededError(), _:
            return True
        case OutputTokenLimitExceeded(), [*_, ModelResponse() as response]:
            return (
                response.finish_reason == "length"
                and not response.usage.output_tokens
                and all(
                    isinstance(part, TextPart) and not part.content
                    for part in response.parts
                )
            )
        case _:
            return _is_server_overflow(error)


def _as_context_overflow(error: ModelHTTPError, /) -> ModelHTTPError:
    """A server's overflow as the `ModelContextWindowExceededError` pydantic-ai compacts on, the error itself otherwise."""
    if isinstance(error, ModelContextWindowExceededError) or not _is_server_overflow(
        error
    ):
        return error

    return ModelHTTPError.for_category(
        ModelContextWindowExceededError,
        status_code=error.status_code,
        model_name=error.model_name,
        body=error.body,
        headers=error.headers,
        provider_error_code=error.provider_error_code,
        provider_error_type=error.provider_error_type,
    )


class _Cut(NamedTuple):
    keep: int
    size: int


def _is_retry(part: ModelRequestPart | ModelResponsePart) -> bool:
    """Whether a part asks the model to retry, the legacy `RetryPromptPart` included.

    One built in memory or handed back as a deferred result can still be in a history,
    and it is told by its kind, since its class is deprecated.
    """
    return isinstance(part, RetryFeedbackPart) or part.part_kind == "retry-prompt"


def _answered_call(part: ModelRequestPart | ModelResponsePart) -> str | None:
    """The tool call a part answers, as pydantic-ai pairs them, `None` for a part that answers none.

    A legacy `RetryPromptPart` bound to a tool answers its call like a `ToolReturnPart`.
    """
    if isinstance(part, ToolReturnPart) or (
        part.part_kind == "retry-prompt" and part.tool_name is not None
    ):
        return part.tool_call_id

    return None


def _cuts(messages: Sequence[ModelMessage]) -> list[_Cut]:
    """The prefixes that can be closed off, ascending, with the tokens they measured when last sent.

    A prefix closes where every tool call is answered and it does not end on a fresh prompt,
    which a summary would drop.
    Input plus output of a response is what the following request sent,
    so a prefix ending in tool returns understates by those returns, which a refusal then corrects.
    """
    cuts: list[_Cut] = []
    open_calls: set[str] = set()
    size = 0

    for keep, message in enumerate(messages, start=1):
        answered = False

        for part in message.parts:
            if isinstance(part, ToolCallPart):
                open_calls.add(part.tool_call_id)
            elif (answer := _answered_call(part)) is not None:
                open_calls.discard(answer)
                answered = True
            elif _is_retry(part):
                answered = True

        if isinstance(message, ModelResponse):
            size = message.usage.total_tokens or size

        if (answered or isinstance(message, ModelResponse)) and not open_calls:
            cuts.append(_Cut(keep, size))

    return cuts


def _plan(messages: Sequence[ModelMessage], max_tokens: int) -> list[int]:
    """How many leading messages each attempt keeps, longest first.

    The first attempt keeps everything the endpoint has served, since an overflow is refused
    before anything is prefilled, and each refusal sheds what the request needs.
    """
    cuts = [cut for cut in _cuts(messages) if cut.size] or [_Cut(len(messages), 0)]
    plan = [cuts[-1].keep]
    budget = cuts[-1].size
    reserve = max_tokens + PROMPT_RESERVE_TOKENS

    for _ in range(MAX_ATTEMPTS - 1):
        smaller = next((c for c in reversed(cuts) if c.size + reserve <= budget), None)

        if smaller is None or smaller.keep >= plan[-1]:
            break

        plan.append(smaller.keep)
        budget = smaller.size

    return plan


@dataclass
class _SummaryFailed(Exception):
    """A summary that failed, with the messages it ended on, which tell whether it overflowed."""

    error: Exception
    messages: Sequence[ModelMessage]


async def _summarize(
    messages: Sequence[ModelMessage],
    ask: Callable[[Sequence[ModelMessage]], Awaitable[str]],
    /,
    *,
    max_tokens: int = SUMMARY_MAX_TOKENS,
    is_overflow: Overflow = is_context_overflow,
) -> str:
    """Summarizes a conversation, summarizing what an overflowing summary shed after it until it covers everything.

    So the summary stands in for every message ahead of where it goes, whatever it had to shed.

    Args:
        messages: The conversation.
        ask: Asks for the summary as the next turn of a prefix of the conversation,
            raising `_SummaryFailed` with the response it ended on where it was cut for length.
        max_tokens: Output cap of the summary.
        is_overflow: Whether an error of `ask`, with the messages its run ended on, means the request did not fit.

    Raises:
        Exception: The error of the last attempt, or of any attempt that did not overflow.
    """
    summary, covered = await _summarize_prefix(
        messages, ask, max_tokens=max_tokens, is_overflow=is_overflow
    )

    while covered < len(messages):
        rest = [
            ModelRequest(parts=[CompactionPart(content=summary)]),
            *messages[covered:],
        ]
        summary, more = await _summarize_prefix(
            rest, ask, max_tokens=max_tokens, is_overflow=is_overflow
        )
        # The summary heading the rest is no message of the conversation.
        covered += more - 1

    return summary


async def _summarize_prefix(
    messages: Sequence[ModelMessage],
    ask: Callable[[Sequence[ModelMessage]], Awaitable[str]],
    /,
    *,
    max_tokens: int,
    is_overflow: Overflow,
) -> tuple[str, int]:
    """The summary of the longest prefix of *messages* that fits, shedding from their tail while it overflows, and its length."""
    *retries, final = _plan(messages, max_tokens)

    for cut in retries:
        try:
            return await ask(messages[:cut]), cut
        except _SummaryFailed as failed:
            if not is_overflow(failed.error, failed.messages):
                raise failed.error from None
        # Any error can mean an overflow, which `is_overflow` decides.
        except Exception as error:
            if not is_overflow(error, ()):
                raise

    try:
        return await ask(messages[:final]), final
    except _SummaryFailed as failed:
        raise failed.error from None


def is_compaction(message: ModelMessage, /) -> bool:
    """Whether a message is a summary, a request holding a `CompactionPart`, which never names a provider.

    Examples:
        >>> is_compaction(ModelRequest(parts=[CompactionPart(content="sum")]))
        True
        >>> is_compaction(ModelResponse(parts=[CompactionPart(content="sum", provider_name="openai")]))
        False
    """
    return isinstance(message, ModelRequest) and _holds_compaction(message)


def _holds_compaction(message: ModelMessage) -> bool:
    return any(isinstance(part, CompactionPart) for part in message.parts)


def compaction_window(messages: Sequence[ModelMessage], /) -> list[ModelMessage]:
    """The messages from the latest summary on, which stands in for everything before it.

    A provider's own compaction in a response is left to its adapter, from its part on.
    Unlike `post_compaction_window`, the window starts at the summary itself
    rather than at the requests ahead of it, whose tool returns answer calls it summarized.

    Examples:
        >>> old = ModelRequest(parts=[UserPromptPart("old")])
        >>> summary = ModelRequest(parts=[CompactionPart(content="sum")])
        >>> new = ModelRequest(parts=[UserPromptPart("new")])
        >>> compaction_window([old, summary, new]) == [summary, new]
        True
    """
    for index in reversed(range(len(messages))):
        message = messages[index]

        if is_compaction(message):
            return list(messages[index:])

        if _holds_compaction(message):
            break

    return post_compaction_window(messages)


def _is_prompt(message: ModelMessage) -> bool:
    parts = message.parts if isinstance(message, ModelRequest) else ()

    return any(isinstance(part, UserPromptPart) for part in parts) and not any(
        isinstance(part, ToolReturnPart) or _is_retry(part) for part in parts
    )


def _boundaries(messages: Sequence[ModelMessage]) -> list[int]:
    """Where a summary can go, ascending.

    Only past a response a model made after the latest summary, since the notes reported
    after a summary are nothing new to summarize, and not past the latest prompt before a model answered it.
    """
    start = len(messages) - len(compaction_window(messages))
    made = next(
        (
            i
            for i, message in enumerate(messages)
            if i >= start and isinstance(message, ModelResponse) and message.model_name
        ),
        len(messages),
    )
    prompt = max(
        (i for i, message in enumerate(messages) if _is_prompt(message)), default=-1
    )
    answered = next(
        (
            i
            for i, message in enumerate(messages)
            if i > prompt and isinstance(message, ModelResponse) and message.model_name
        ),
        len(messages),
    )

    return [
        cut.keep
        for cut in _cuts(messages)
        if cut.keep > made and (cut.keep <= prompt or cut.keep > answered)
    ]


def compaction_cut(messages: Sequence[ModelMessage], /) -> int | None:
    """Where the summary of a history goes, `None` where none can.

    It goes after the history where that closes it, or ahead of a trailing request,
    such as a prompt, which is never summarized and follows the summary.

    Examples:
        >>> ask = ModelRequest(parts=[UserPromptPart("hi")])
        >>> answer = ModelResponse(parts=[TextPart("hello")], model_name="m")
        >>> compaction_cut([ask, answer]), compaction_cut([ask, answer, ask]), compaction_cut([ask])
        (2, 2, None)
    """
    boundaries = _boundaries(messages)

    if len(messages) in boundaries:
        return len(messages)

    if (
        messages
        and isinstance(messages[-1], ModelRequest)
        and len(messages) - 1 in boundaries
    ):
        return len(messages) - 1

    return None


def place_compactions(
    messages: Sequence[ModelMessage], records: Iterable[CompactionRecord], /
) -> list[ModelMessage]:
    """A run's full conversation with what each compaction of *records* wrote right after the messages it summarized.

    pydantic-ai keeps what a compaction wrote, its summary and the notes after it, ahead of the messages
    the run appended after it, but behind the messages of the given history it kept, such as a prompt sent again,
    which a window from the summary on would leave out.
    They move as one, so the conversation holds them in the order the compacted request sent them,
    which a later run sends again from the cache.
    It drops what the last compaction wrote when the request it was made for failed,
    of which the summary is kept, so a later run continues from it rather than summarizing again.

    Examples:
        >>> prompt = ModelRequest(parts=[UserPromptPart("hi")])
        >>> answer = ModelResponse(parts=[TextPart("hello")], model_name="m")
        >>> part = CompactionPart(content="sum")
        >>> summary = ModelRequest(parts=[part])
        >>> record = CompactionRecord(part=part, handler="h", reason="manual", model_name="m",
        ...     provider_name="p", messages_before=3, messages_after=2, kept_from=1,
        ...     part_message_index=0, part_index=0, replaced=[prompt, answer, prompt])
        >>> place_compactions([prompt, answer, prompt, summary], [record]) == [prompt, answer, summary, prompt]
        True
        >>> place_compactions([prompt, answer, prompt], [record]) == [prompt, answer, summary, prompt]
        True
        >>> note = ModelRequest(parts=[UserPromptPart("note")])
        >>> noted = replace(record, kept_from=2, messages_after=3)
        >>> place_compactions([prompt, answer, prompt, summary, note], [noted]) == [prompt, answer, summary, note, prompt]
        True
    """
    placed = list(messages)
    records = list(records)

    for position, record in enumerate(records):
        summarized = record.summarized or []
        holder = next(
            (
                index
                for index, message in enumerate(placed)
                if any(part is record.part for part in message.parts)
            ),
            None,
        )

        # An earlier compaction missing from the conversation was discarded for a later one.
        if not summarized or (holder is None and position < len(records) - 1):
            continue

        after = next(
            (
                index
                for index in reversed(range(len(placed) if holder is None else holder))
                if placed[index] == summarized[-1]
            ),
            None,
        )

        if after is not None:
            if holder is None:
                written = [ModelRequest(parts=[record.part])]
            else:
                start = holder - record.part_message_index
                written = placed[start : start + record.kept_from]
                del placed[start : start + record.kept_from]

            placed[after + 1 : after + 1] = written

    return placed


@dataclass(frozen=True, slots=True, kw_only=True)
class SummaryRetries:
    """How a summary request retries an error, like the `RetryOnModelErrors` of pydantic-ai does for a run.

    It waits as long as the error asks, or one second doubling for each retry, and gives up on a longer wait than `max_delay`.

    Args:
        retry_on: The errors to retry.
        max_attempts: How often a request is attempted, the first attempt included.
        max_delay: The longest wait before a retry, in seconds.
    """

    retry_on: tuple[type[ModelAPIError], ...] = TRANSIENT_MODEL_ERRORS
    max_attempts: int = 3
    max_delay: float = 30.0


def _compact_prompt[D](ctx: RunContext[D], /) -> str:
    return COMPACT_PROMPT


@dataclass(kw_only=True)
class SummaryCompaction[D](AbstractCapability[D]):
    """Compacts a history into a summary, after the context window refused it or on request.

    The summary goes at `compaction_cut`, in a request ahead of the messages after the cut,
    and covers everything when the cut closes the history, such as after refused tool returns.
    It is asked of the model serving the conversation with the messages, instructions, and tools
    of the conversation's own request, the prompt one more user turn after them,
    so the provider answers everything ahead of the prompt from its cache.
    The tools stay declared, and a summary that calls one anyway is asked again with them withheld,
    which pays a full prefill once.
    A summary that overflows itself sheds messages from its tail, which are summarized again after it,
    so the summary covers everything up to the cut.
    Every `ToolNote` of the run reports its reads again after the summary,
    since pydantic-ai sends the compacted request without asking the notes again.
    pydantic-ai fails a refused request whose compaction failed with the refusal,
    which no retry of the run takes for transient, so a summary request retries an error itself (`SummaryRetries`).
    The overflows of llama.cpp and SGLang are raised as `ModelContextWindowExceededError`,
    which pydantic-ai compacts on.

    Args:
        prompt: Renders the request for the summary from the run, in the language of its conversation.
        model_settings: Settings of the summary on top of the conversation's, which leave the cached prefix intact.
        is_overflow: Whether an error of a summary, with the messages it ended on, means its request did not fit.
        retries: How a summary request retries an error.
    """

    prompt: Render[D] = _compact_prompt
    model_settings: ModelSettings = field(
        default_factory=lambda: ModelSettings(
            max_tokens=SUMMARY_MAX_TOKENS, thinking=False
        )
    )
    is_overflow: Overflow = is_context_overflow
    retries: SummaryRetries = field(default_factory=SummaryRetries)

    @override
    async def compact_history(
        self, ctx: RunContext[D], request: CompactionRequest
    ) -> CompactionResult | None:
        """The history summarized up to its cut, `None` for a history without one."""
        messages = request.messages

        if (cut := compaction_cut(messages)) is None:
            return None

        conversation = request.conversation_request
        settings = merge_model_settings(conversation.settings, self.model_settings)
        prompt = ModelRequest(parts=[UserPromptPart(self.prompt(ctx))])
        usage = RequestUsage()

        async def ask(prefix: Sequence[ModelMessage]) -> str:
            return await _summary(
                conversation, settings, [*prefix, prompt], usage, self.retries
            )

        summary = await _summarize(
            messages[:cut],
            ask,
            max_tokens=(settings or {}).get("max_tokens", SUMMARY_MAX_TOKENS),
            is_overflow=self.is_overflow,
        )
        part = CompactionPart(content=summary)
        head = ModelRequest(parts=[part])
        notes = [
            message
            for note in ctx.capabilities.values()
            if isinstance(note, ToolNote)
            for message in await note.messages(ctx, [head])
        ]
        compacted = [head, *notes]

        return CompactionResult(
            messages=[*compacted, *messages[cut:]],
            part=part,
            handler=COMPACTION,
            usage=usage,
            kept_from=len(compacted),
        )

    @override
    def get_wrapper_model(self, model: Model) -> Model:
        """The model raising the overflows of llama.cpp and SGLang as pydantic-ai recognizes them."""
        return _OverflowModel(model)


async def _summary(
    conversation: CompactionModelRequest,
    settings: ModelSettings | None,
    messages: list[ModelMessage],
    usage: RequestUsage,
    retries: SummaryRetries,
) -> str:
    """The summary *messages* end asking for, sent as the request of *conversation*, its usage added to *usage*.

    Raises:
        _SummaryFailed: The summary was cut for length, with the response it ended on.
    """
    model = conversation.model
    parameters = conversation.parameters

    for tools in (parameters, replace(parameters, function_tools=[], output_tools=[])):
        response = await _request(
            model, model.prepare_messages(messages, tools), settings, tools, retries
        )
        usage.incr(response.usage)

        if response.finish_reason == "length":
            raise _SummaryFailed(
                OutputTokenLimitExceeded("The summary hit the token limit"), [response]
            )

        if not response.tool_calls:
            return (response.text or "").strip()

    raise UnexpectedModelBehavior("The summary called a tool that was withheld")


async def _request(
    model: Model,
    messages: list[ModelMessage],
    settings: ModelSettings | None,
    parameters: ModelRequestParameters,
    retries: SummaryRetries,
) -> ModelResponse:
    """The response of *model*, asked again after an error as *retries* allow."""
    for attempt in range(1, retries.max_attempts):
        try:
            return await model.request(messages, settings, parameters)
        except retries.retry_on as error:
            delay = (
                min(2 ** (attempt - 1), retries.max_delay)
                if error.retry_after is None
                else error.retry_after
            )

            # A provider asking for a longer wait would hold the conversation that long.
            if delay > retries.max_delay:
                raise

            await asyncio.sleep(delay)

    return await model.request(messages, settings, parameters)


class _OverflowModel(WrapperModel):
    """Raises the overflows of llama.cpp and SGLang as `ModelContextWindowExceededError`, see `SummaryCompaction`."""

    @override
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        try:
            return await super().request(
                messages, model_settings, model_request_parameters
            )
        except ModelHTTPError as error:
            raise _as_context_overflow(error) from error

    @override
    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[Any]:
        try:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                yield stream
        except ModelHTTPError as error:
            raise _as_context_overflow(error) from error


@dataclass(kw_only=True)
class CompactionWindow[D](AbstractCapability[D]):
    """Sends each request the window from the latest summary on, keeping the stored history whole.

    A workaround until pydantic-ai honors compaction boundaries for every adapter (issue #7289).
    """

    async def before_model_request(
        self, ctx: RunContext[D], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Replaces the messages of the request with their compaction window."""
        request_context.messages = compaction_window(request_context.messages)

        return request_context
