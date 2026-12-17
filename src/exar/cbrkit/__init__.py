"""cbrkit as the case-based reasoning of exar, needs the `cbrkit` extra.

- `StorageMemory`: Any cbrkit storage whose current cases cbrkit retrievers score, such as a case base on disk.
- `IndexMemory`: A cbrkit index that searches its own text, such as a vector database of typed rows, with the steps of any retriever, such as one of its reader and a reranker.
- `WritableIndexMemory`: An index memory which can also change the cases.
- `Adapt`: A cbrkit adaptation, such as a `cbrkit.adapt.llm.Rewrite`, as an `exar.typing.Adaptation`.
- `case_base_tools`: Any cbrkit system, fixed or resolved per call from a tool argument such as a case base path, as exar tools with their effects and results that tell a model the ranking with why cases match, the case base (`describe`), and planned changes, with `traced_models` for traced language model calls, and `Resolved` with a `Commit` for hosts that approve and apply all planned changes at once.
- `RetrievalMetric`: The ranking metrics of cbrkit as a pydantic-evals evaluator, also needs the `eval` extra.

The memories translate the changes, hits, conflicts, and refusals of cbrkit into those of exar,
so hosts catch the errors of `exar.errors` only, and `exar.cbrkit.convert` offers the translations to code of its own.
They are configured in Python only, a `Gated` memory wraps them like any other `exar.typing.Memory`.
Any pair measure of cbrkit, such as `cbrkit.sim.strings.Levenshtein()`, also scores an `exar.memory.InMemory`.
`exar.bpmn` and the experience of runs and reuse of processes of `exar.experience` build on cbrkit as well,
where cbrkit means its `cbrkit.system.System`, the one bridge to case-based reasoning:
`StorageExperience` adapts one and `case_base_tools` exposes one, while the memories above stay retrieval-only over storages and retrievers.
"""

from typing import TYPE_CHECKING

from .._lazy import EXTRAS
from . import convert
from ._adapt import Adapt
from ._memory import IndexMemory, StorageMemory, WritableIndexMemory
from ._tools import CaseBaseTool, Commit, Resolved, case_base_tools, traced_models

if TYPE_CHECKING:
    from ._eval import RetrievalMetric

__all__ = [
    "Adapt",
    "CaseBaseTool",
    "Commit",
    "IndexMemory",
    "Resolved",
    "RetrievalMetric",
    "StorageMemory",
    "WritableIndexMemory",
    "case_base_tools",
    "convert",
    "traced_models",
]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(
        __name__,
        {
            "RetrievalMetric": "._eval",
        },
    )
