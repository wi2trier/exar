"""File formats the tools read in place, without the dependencies of the tools that read them."""

from collections.abc import Mapping
from types import MappingProxyType

__all__ = ["DELIMITERS", "TABULAR_SUFFIXES"]

DELIMITERS: Mapping[str, str] = MappingProxyType({".csv": ",", ".tsv": "\t"})
"""What separates the fields of each delimited format, decided by its suffix alone, never sniffed."""

TABULAR_SUFFIXES: frozenset[str] = frozenset(
    {*DELIMITERS, ".parquet", ".xlsx", ".xlsb", ".xls"}
)
"""Extensions a SQL query can be run against."""
