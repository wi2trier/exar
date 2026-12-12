from dataclasses import dataclass

from pydantic_evals import Case
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, HasMatchingSpan

from exar.agents import run
from exar.eval import AnswerabilityJudge, KeyFact, KeyFacts, evaluate
from exar.eval.assessment import span_tree
from exar.policy import allow_all
from exar.typing import Decide, Question, RunConfig, Trace, Verdict


def decide[T](decision: T, prompts: list[str]) -> Decide[T]:
    """A decision that answers a fixed value and records the texts it is asked about."""

    async def answer(question: Question) -> T:
        prompts.append(question.text)

        return decision

    return answer


async def answer(output: str, question: str = "Capital of France?") -> Trace[str, str]:
    async def solve(task: str) -> str:
        return output

    return await run(solve, question, RunConfig(policy=allow_all))


FACTS = [KeyFact(text="Paris"), KeyFact(text="since 508", importance="nice")]


async def test_key_facts() -> None:
    prompts: list[str] = []
    assessment = await evaluate(await answer("It is paris."), [KeyFacts(facts=FACTS)])

    assert (assessment.scores, assessment.assertions) == (
        {"KeyFacts": 0.5},
        {"KeyFacts_passed": True},
    )

    assessment = await evaluate(
        await answer("Capital since 508."),
        [KeyFacts(facts=FACTS, decide=decide([2], prompts))],
    )

    assert (assessment.verdict.score, assessment.verdict.passed) == (0.5, False)
    assert "1. Paris" in prompts[0]


async def test_answerability_and_spans_with_case() -> None:
    case = Case[str, str, None](
        inputs="Capital of France?",
        evaluators=(HasMatchingSpan(query={"name_equals": "invoke_agent solve"}),),
    )
    trace = await answer("Paris")
    assessment = await evaluate(
        trace,
        [AnswerabilityJudge(expected="unanswerable", decide=decide("answerable", []))],
        case=case,
    )

    assert assessment.assertions == {
        "AnswerabilityJudge": False,
        "HasMatchingSpan": True,
    }
    assert assessment.verdict == Verdict(
        score=0.5,
        passed=False,
        reason="AnswerabilityJudge: Treated as answerable, expected unanswerable",
    )
    assert span_tree(trace).roots[0].attributes == trace.root.attributes


async def test_score_only_verdict_passes_at_the_threshold() -> None:
    @dataclass
    class Score(Evaluator[str, str, None]):
        value: float

        def evaluate(self, ctx: EvaluatorContext[str, str, None]) -> float:
            return self.value

    trace = await answer("Paris")

    assert not (await evaluate(trace, [Score(0.0)])).verdict.passed
    assert (await evaluate(trace, [Score(0.7)])).verdict.passed
    assert not (await evaluate(trace, [Score(0.7)], threshold=0.8)).verdict.passed
