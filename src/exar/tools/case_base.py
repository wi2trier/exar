"""The operations of a cbrkit case base on disk as tools, a loader of `exar.cbrkit.case_base_tools`.

`CaseBase` references the specification of cbrkit by file: `cbrkit.system.System.from_path` reads the case base with its sidecar,
and every operation the sidecar enables, such as `retrieve`, `reuse`, or `retain`, becomes one tool, typed with the models of the cases.
Operations that write the case base have the effect `"write"`, so policies ask before they run,
and the language models the sidecar names are traced (`exar.cbrkit.traced_models`).
It needs the `cbrkit` extra only when the tools are built, any other `cbrkit.system.System` is exposed by `exar.cbrkit.case_base_tools`.
"""

from dataclasses import dataclass
from pathlib import Path

from .._lazy import EXTRAS
from ..schema import Family, serializable
from ..typing import Tool

__all__ = ["TOOLS", "CaseBase"]


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class CaseBase:
    """A cbrkit case base on disk whose operations are tools.

    Args:
        casebase: The case base file or folder, a relative path resolves against the working directory.
        config: The sidecar, `<casebase>.cbrkit.json` if None.
        prefix: Prepended to the names of the operations, so that several case bases tell their tools apart.
        reviewed: Whether `retain` and `maintain` ask the policy and approver of the run about every planned change before they apply it.
    """

    casebase: Path
    config: Path | None = None
    prefix: str = ""
    reviewed: bool = False

    def tools(self) -> list[Tool]:
        """One tool per operation that the sidecar enables.

        Raises:
            exar.errors.MissingExtra: If the `cbrkit` extra is missing.
        """
        with EXTRAS.hint("CaseBase", "cbrkit"):
            from cbrkit.io import companion
            from cbrkit.spec import read
            from cbrkit.system import System

            from ..cbrkit import case_base_tools, traced_models

        sidecar = self.config or companion(self.casebase, "sidecar")
        models = traced_models(read(sidecar))

        return list(
            case_base_tools(
                System.from_path(self.casebase, sidecar, models=models),
                prefix=self.prefix,
                reviewed=self.reviewed,
            ).values()
        )


TOOLS = Family("tool", (CaseBase,))
