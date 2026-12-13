"""Evaluation of agentic applications with pydantic-evals, from single runs to learning over time, needs the `eval` extra.

pydantic-evals is the standard of exar: its evaluators assess runs, its cases carry the gold data,
and its datasets drive learning curves and optimization.

- `assessment`: `evaluate` runs pydantic-evals evaluators on an exar trace into an `exar.typing.Assessment`, `verdict_of` summarizes their results,
  `Evaluate` is the agent that does so as the revise agent of an `exar.experience.CbrCycle`,
  and `span_tree` converts a trace into a pydantic-evals span tree.
- `evaluators`: Native pydantic-evals evaluators for key facts, answerability, and questions to a judge (`Judged`),
  and `exar.cbrkit.RetrievalMetric` for retrieval metrics.
- `sequence`: `evaluate_sequence` evaluates an application that learns on a sequence of test cases into a `LearningCurve`.
- `optimization`: Reflective optimization of the instructions of an agent.
- `datasets`: Assessed runs as lossless chat datasets for fine-tuning and reinforcement learning.
"""

from . import assessment, datasets, evaluators, optimization, sequence
from .assessment import Evaluate, evaluate, verdict_of
from .datasets import export
from .evaluators import (
    Answerability,
    AnswerabilityJudge,
    Judged,
    KeyFact,
    KeyFacts,
)
from .optimization import optimize
from .sequence import LearningCurve, evaluate_sequence

__all__ = [
    "Answerability",
    "AnswerabilityJudge",
    "Evaluate",
    "Judged",
    "KeyFact",
    "KeyFacts",
    "LearningCurve",
    "assessment",
    "datasets",
    "evaluate",
    "evaluate_sequence",
    "evaluators",
    "export",
    "optimization",
    "optimize",
    "sequence",
    "verdict_of",
]
