"""A tool that queries tables with SQL, configured as a serializable class.

`Table` loads spreadsheets, delimited files, and Parquet files below mounts as Polars frames and runs DuckDB SQL over them,
so a large table costs a small result.
It types what a file stores as text, reports what it could not type, and guesses the header rows of a sheet that carries a title.
It needs the `table` extra.
"""

from typing import TYPE_CHECKING

from ..._lazy import EXTRAS
from ...schema import Family
from . import result, tool
from .tool import Table

if TYPE_CHECKING:
    from . import frames, hints

__all__ = ["TOOLS", "Table", "frames", "hints", "result", "tool"]

if not TYPE_CHECKING:
    __getattr__ = EXTRAS.lazy(__name__, submodules=__all__)

TOOLS = Family("tool", (Table,))
