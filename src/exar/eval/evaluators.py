"""Native pydantic-evals evaluators for agentic applications: key facts, answerability, and judged questions.

They run in pydantic-evals datasets like its own evaluators, and on exar traces through `exar.eval.evaluate`.
The judges ask an `exar.typing.Decide`, such as `exar.pydantic_ai.decision.decide` of a model or any agent of the same signature,
and `Judged` asks an `exar.typing.Judge` a yes/no question about the output and scores its probability.
`KeyFacts` and `Judged` report a score under their name and whether it passed under `<name>_passed`, see `scored`,
and `exar.cbrkit.RetrievalMetric` adds the ranking metrics of cbrkit.

Examples:
    >>> import asyncio
    >>> from pydantic_evals import Case, Dataset
    >>> facts = KeyFacts(facts=[KeyFact(text="paris"), KeyFact(text="since 508", importance="nice")])
    >>> dataset = Dataset[str, str, None](name="capitals", cases=[Case(inputs="Capital of France?")], evaluators=[facts])
    >>> report = asyncio.run(dataset.evaluate(lambda question: asyncio.sleep(0, "Paris"), progress=False))
    >>> report.cases[0].scores["KeyFacts"].value, report.cases[0].assertions["KeyFacts_passed"].value
    (0.5, True)
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Literal, override

from pydantic_evals.evaluators import (
    EvaluationReason,
    Evaluator,
    EvaluatorContext,
    EvaluatorOutput,
)

from ..agents import call
from ..text import as_text, tagged
from ..typing import Decide, Judge, Question

__all__ = [
    "Answerability",
    "AnswerabilityJudge",
    "Judged",
    "KeyFact",
    "KeyFacts",
    "Scored",
    "scored",
]

KEY_FACTS = """Decide which key facts the answer states, in any wording.
Respond with the numbers of the stated key facts."""

ANSWERABILITY = """Classify how the answer treats the question:
answerable if it answers the question fully, partial if it answers only a part,
and unanswerable if it declines or states that the information is missing."""

type Answerability = Literal["answerable", "partial", "unanswerable"]
"""How an answer treats its question, after MTRAG (Katsis et al. 2025, arXiv 2501.03468)."""


def scored(
    name: str, score: float, passed: bool, reason: str
) -> dict[str, EvaluationReason]:
    """A score under a name and whether it passed under `<name>_passed`, as the evaluators of exar report them."""
    return {
        name: EvaluationReason(value=score, reason=reason),
        f"{name}_passed": EvaluationReason(value=passed, reason=reason),
    }


@dataclass(repr=False, kw_only=True)
class Scored(Evaluator[object, object, object], ABC):
    """An evaluator that reports under a name of its own, which `scored` and the other evaluators of exar derive from.

    Args:
        evaluation_name: Name of the score or assertion in reports, the class name by default.
    """

    evaluation_name: str | None = None

    @override
    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name or self.get_serialization_name()

    @override
    @abstractmethod
    def evaluate(
        self, ctx: EvaluatorContext[object, object, object]
    ) -> EvaluatorOutput | Awaitable[EvaluatorOutput]: ...


@dataclass(slots=True, frozen=True, kw_only=True)
class KeyFact:
    """A fact that a good answer states.

    Args:
        text: The fact, such as an excerpt of the gold answer.
        importance: Whether a good answer has to state it or merely should.
    """

    text: str
    importance: Literal["must", "nice"] = "must"


@dataclass(repr=False, kw_only=True)
class KeyFacts(Scored):
    """Scores the share of key facts the output states, passing if it states every must fact.

    Without a `decide`, the output states a fact that it contains ignoring case,
    a decision also recognizes paraphrases.

    Args:
        facts: The key facts.
        decide: Decides the numbers of the key facts the output states, such as `exar.pydantic_ai.decision.decide` of a model.
    """

    facts: Sequence[KeyFact]
    decide: Decide[list[int]] | None = None

    @override
    async def evaluate(
        self, ctx: EvaluatorContext[object, object, object]
    ) -> dict[str, EvaluationReason]:
        name = self.get_default_evaluation_name()

        if not self.facts:
            return scored(name, 1.0, True, "No key facts")

        output = as_text(ctx.output)

        if self.decide is None:
            stated = {
                index
                for index, fact in enumerate(self.facts, 1)
                if fact.text.casefold() in output.casefold()
            }
        else:
            facts = "\n".join(
                f"{index}. {fact.text}" for index, fact in enumerate(self.facts, 1)
            )
            text = "\n\n".join((tagged("facts", facts), tagged("answer", output)))
            stated = set(
                await call(
                    self.decide,
                    Question(instructions=KEY_FACTS, text=text),
                    name="key_facts",
                )
            )

        missing = [
            fact for index, fact in enumerate(self.facts, 1) if index not in stated
        ]

        return scored(
            name,
            1 - len(missing) / len(self.facts),
            all(fact.importance != "must" for fact in missing),
            "Missing key facts: " + ", ".join(fact.text for fact in missing)
            if missing
            else "States every key fact",
        )


@dataclass(repr=False, kw_only=True)
class AnswerabilityJudge(Scored):
    """Asks a decision whether the output treats the question in the inputs as answerable as expected.

    Args:
        expected: The gold answerability.
        decide: Classifies how the output treats the question, such as `exar.pydantic_ai.decision.decide` of a model.
    """

    expected: Answerability
    decide: Decide[Answerability]

    @override
    async def evaluate(
        self, ctx: EvaluatorContext[object, object, object]
    ) -> EvaluationReason:
        text = f"{tagged('question', ctx.inputs)}\n\n{tagged('answer', ctx.output)}"
        actual = await call(
            self.decide,
            Question(instructions=ANSWERABILITY, text=text),
            name="answerability",
        )

        return EvaluationReason(
            value=actual == self.expected,
            reason=f"Treated as {actual}, expected {self.expected}",
        )


@dataclass(repr=False, kw_only=True)
class Judged(Scored):
    """Scores the probability of yes that a judge gives to a question about the inputs and the output.

    A decision model answers with a calibrated probability, so the score is graded rather than pass or fail.
    The judge sees the inputs and the output framed by tags, and the question names them as such.

    Args:
        question: The yes/no question, such as "Is the answer grounded in the question?".
        judge: Answers the question, such as `exar.pydantic_ai.decision.judge` of a model.
        threshold: Probability from which the output passes.

    Examples:
        >>> import asyncio
        >>> from pydantic_evals import Case, Dataset
        >>> async def polite(question: Question) -> float:
        ...     return 0.9 if "please" in question.text else 0.1
        >>> judged = Judged(question="Is the answer polite?", judge=polite)
        >>> dataset = Dataset[str, str, None](name="manners", cases=[Case(inputs="Pass the salt")], evaluators=[judged])
        >>> report = asyncio.run(dataset.evaluate(lambda task: asyncio.sleep(0, "Here, please."), progress=False))
        >>> report.cases[0].scores["Judged"].value, report.cases[0].assertions["Judged_passed"].value
        (0.9, True)
    """

    question: str
    judge: Judge
    threshold: float = 0.5

    @override
    async def evaluate(
        self, ctx: EvaluatorContext[object, object, object]
    ) -> dict[str, EvaluationReason]:
        text = f"{tagged('inputs', ctx.inputs)}\n{tagged('output', ctx.output)}"
        probability = await call(
            self.judge, Question(instructions=self.question, text=text), name="judge"
        )

        return scored(
            self.get_default_evaluation_name(),
            probability,
            probability >= self.threshold,
            f"Probability {probability:.2f} of yes to: {self.question}",
        )
