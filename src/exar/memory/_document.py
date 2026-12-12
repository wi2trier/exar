"""A text with metadata, the document of a `Mounted` memory."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self, override

import yaml

from .._shared.bounded import BoundedLoader, TreeDumper
from ..helpers import frozendict
from ..typing import JsonEntry

__all__ = ["Document"]


@dataclass(slots=True, frozen=True, kw_only=True)
class Document:
    """A text with metadata, stored as a file with the metadata as YAML frontmatter, whose string is its text.

    Conventional metadata are `confidence` from 0 to 1 and the provenance:
    `source`, `derived_from`, `generated_by`, and `verified_by`.

    Args:
        text: The content without frontmatter.
        meta: The metadata, frozen so that a document is hashable if its metadata are.

    Examples:
        >>> document = Document.parse("---\\nconfidence: 0.8\\n---\\nThe sky is blue.\\n")
        >>> document.text, dict(document.meta), str(document) == document.text
        ('The sky is blue.\\n', {'confidence': 0.8}, True)
        >>> Document.parse(document.dump()) == document, hash(document) == hash(Document.parse(document.dump()))
        (True, True)
        >>> Document.parse('---\\n{"source": "web"}\\n---\\nJSON works too').meta["source"]
        'web'
        >>> dict(Document.parse("---\\na: &x [1]\\nb: *x\\n---\\nAliases load").meta)
        {'a': [1], 'b': [1]}
    """

    text: str
    meta: frozendict[str, JsonEntry] = field(default_factory=frozendict)

    @override
    def __str__(self) -> str:
        """The text, which measures and indexes score, such as the default `text` of an `InMemory`."""
        return self.text

    @classmethod
    def parse(cls, content: str, /) -> Self:
        """Reads a document from text with optional YAML or JSON frontmatter.

        Text whose frontmatter is no valid mapping is kept whole as the text,
        and so is one that YAML cannot load, such as an invalid date, one nested beyond the recursion limit,
        or one whose aliases expand it far beyond its text, see `BoundedLoader`.
        """
        lines = content.splitlines(keepends=True)
        end = next(
            (i for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None
        )

        if not lines or lines[0].rstrip() != "---" or end is None:
            return cls(text=content)

        try:
            meta = yaml.load("".join(lines[1:end]), Loader=BoundedLoader) or {}
        except yaml.YAMLError, ValueError, RecursionError:
            return cls(text=content)

        if not isinstance(meta, Mapping):
            return cls(text=content)

        return cls(text="".join(lines[end + 1 :]), meta=frozendict(meta))

    def dump(self) -> str:
        """Writes the document as text with its metadata as YAML frontmatter, if any."""
        if not self.meta:
            return self.text

        header = yaml.dump(
            dict(self.meta), Dumper=TreeDumper, sort_keys=False, allow_unicode=True
        )

        return f"---\n{header}---\n{self.text}"
