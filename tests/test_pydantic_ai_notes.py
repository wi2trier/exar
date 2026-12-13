import asyncio
from collections.abc import Callable, Sequence

from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserContent,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from exar.pydantic_ai.compaction import compaction_window, is_compaction
from exar.pydantic_ai.experience import ExperienceNote, ExperienceTool
from exar.pydantic_ai.notes import Read, RunNote, ToolNote, latest_read
from exar.typing import Assessment, Edit, Experience, Failed, Hit


def _reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart("ok")])


def _turns(
    note: ToolNote[str], deps: Sequence[str], compact: Sequence[bool]
) -> list[ModelMessage]:
    agent = Agent(FunctionModel(_reply), deps_type=str, capabilities=[note])
    history: list[ModelMessage] = []

    for dep, compacted in zip(deps, compact, strict=True):
        if compacted:
            history.append(ModelResponse(parts=[CompactionPart(content="gist")]))

        history = asyncio.run(
            agent.run("hi", deps=dep, message_history=history)
        ).all_messages()

    return history


def _reads(history: Sequence[ModelMessage]) -> list[str]:
    return [
        part.model_response_str()
        for message in history
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def test_a_note_once_per_window_is_reported_again_after_a_compaction() -> None:
    async def memory(
        ctx: RunContext[str], window: Sequence[ModelMessage]
    ) -> list[Read]:
        if latest_read(window, "read_memory") is not None:
            return []

        return [Read(tool="read_memory", content=ctx.deps)]

    history = _turns(
        ToolNote(reads=memory, metadata={"hidden": True}),
        ["a", "b", "c"],
        [False, False, True],
    )

    assert _reads(history) == ["a", "c"]
    assert all(
        m.metadata == {"hidden": True}
        for m in history
        if any(isinstance(p, ToolReturnPart) for p in m.parts)
    )


def test_a_note_reports_a_changed_result_and_skips_an_unchanged_one() -> None:
    async def assistant(
        ctx: RunContext[str], window: Sequence[ModelMessage]
    ) -> list[Read]:
        return [Read(tool="read_assistant", content=ctx.deps, args={"scope": "user"})]

    history = _turns(ToolNote(reads=assistant), ["a", "a", "b"], [False, False, False])

    assert _reads(history) == ["a", "b"]


def test_stored_histories_keep_their_markers() -> None:
    """The shapes exar reads back from stored histories, see `exar.pydantic_ai`."""
    stored = ModelMessagesTypeAdapter.validate_json("""[
        {"kind": "request", "parts": [{"part_kind": "user-prompt", "content": "old"}]},
        {"kind": "request", "parts": [{"part_kind": "compaction", "content": "sum"}]},
        {"kind": "response", "parts": [
            {"part_kind": "tool-call", "tool_name": "read_memory", "args": {}, "tool_call_id": "1"}
        ]},
        {"kind": "request", "parts": [
            {"part_kind": "tool-return", "tool_name": "read_memory", "content": "- likes tea", "tool_call_id": "1"}
        ]}
    ]""")
    window = compaction_window(stored)

    assert is_compaction(stored[1])
    assert window[0] is stored[1]
    assert latest_read(window, "read_memory") == "- likes tea"


def test_a_rewriting_run_note_is_fixed_text_ahead_of_instruction_callables() -> None:
    sent: list[list[tuple[str, bool]]] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = info.model_request_parameters.instruction_parts or []
        sent.append([(part.content, part.dynamic) for part in parts])
        return _reply(messages, info)

    agent = Agent(
        FunctionModel(reply),
        deps_type=str,
        instructions=lambda ctx: "callable",
        capabilities=[
            RunNote[str](render=lambda ctx: f"tools {ctx.deps}", on_change="rewrite")
        ],
    )
    first = asyncio.run(agent.run("hi", deps="a")).all_messages()
    asyncio.run(agent.run("hi", deps="b", message_history=first))

    assert sent == [
        [("tools a", False), ("callable", True)],
        [("tools b", False), ("callable", True)],
    ]


def test_a_run_keeps_its_state_off_the_shared_capability() -> None:
    sent: list[str | None] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(
            "".join(
                part.content
                for part in info.model_request_parameters.instruction_parts or []
            )
        )

        return _reply(messages, info)

    note = RunNote[str](render=lambda ctx: f"for {ctx.deps}", on_change="rewrite")
    agent = Agent(FunctionModel(reply), deps_type=str, capabilities=[note])
    asyncio.run(agent.run("hi", deps="a"))
    asyncio.run(agent.run("hi", deps="b"))

    assert sent == ["for a", "for b"]
    assert note.state is None


class _Cases(Experience[int, str, str]):
    async def retrieve(
        self, task: str, /, *, limit: int = 3, passed: bool = False
    ) -> Sequence[Hit[int, Assessment[str, str | Failed]]]:
        return []

    async def retain(
        self, assessments: Sequence[Assessment[str, str | Failed]], /
    ) -> Sequence[Edit[int, Assessment[str, str | Failed]]]:
        raise NotImplementedError

    async def forget(
        self, select: Callable[[Assessment[str, str | Failed]], bool], /, *, reason: str
    ) -> Sequence[Edit[int, Assessment[str, str | Failed]]]:
        raise NotImplementedError


async def _hint(runs: Sequence[Assessment[str, str | Failed]], task: str, /) -> str:
    return f"hint for {task}"


def _task(prompt: str | Sequence[UserContent]) -> str | None:
    return prompt if isinstance(prompt, str) else None


def test_experience_reaches_the_run_as_a_read_or_as_a_tool() -> None:
    note = ExperienceNote[None, str, str](experience=_Cases(), task=_task, hints=_hint)
    tool = ExperienceTool[None, str, str](experience=_Cases(), task=_task, hints=_hint)
    noting = Agent(TestModel(), deps_type=type(None), capabilities=[note])
    calling = Agent(
        TestModel(call_tools=["retrieve_experience"]),
        deps_type=type(None),
        capabilities=[tool],
    )
    noted = asyncio.run(noting.run("sum")).all_messages()
    called = asyncio.run(calling.run("sum")).all_messages()
    read = latest_read(noted, "retrieve_experience")

    assert read == "hint for sum"
    assert "hint for" in str([m.parts for m in called])
    assert note.state is None
