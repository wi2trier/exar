"""A registry of components by id, which knows what is installed and routes files to the components that read them.

A host registers its parsers and chunkers as `Registration`s, which say how to build them, what they need,
and which file extensions they read.
`Registry.available` leaves out those whose requirements are missing, without importing them,
and `Registry.route` picks the first available one that claims the extension of a file for automatic routing.
A host adds its own fields to a registration by subclassing it, such as the label shown to its users.
"""

import shutil
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePath
from typing import Any

from .._shared.lazy import installed
from .host import Host

__all__ = ["Registration", "Registry", "match_extension"]


def match_extension(filename: str, extensions: Collection[str], /) -> str:
    """The longest extension of a file that is among the extensions, else its last suffix, empty without one.

    Examples:
        >>> match_extension("Archive.TAR.gz", {".tar.gz"}), match_extension("notes.md", {".txt"}), match_extension("Makefile", set())
        ('.tar.gz', '.md', '')
    """
    suffixes = PurePath(filename).suffixes

    for index in range(len(suffixes)):
        if (extension := "".join(suffixes[index:]).casefold()) in extensions:
            return extension

    return suffixes[-1].casefold() if suffixes else ""


@lru_cache(maxsize=128)
def _installed(dependencies: tuple[str, ...], executables: tuple[str, ...]) -> bool:
    return all(map(installed, dependencies)) and all(
        shutil.which(name) is not None for name in executables
    )


@dataclass(slots=True, frozen=True, kw_only=True)
class Registration[T]:
    """A component as a host registers it: how to build it, what it needs, and which files it reads.

    Args:
        build: Builds it from the options of an operator and the facts of the host,
            raising `ValueError` or `pydantic.ValidationError` for options it refuses, see `exar.ingest.host.configure`.
        dependencies: Top-level modules it needs installed.
        executables: Executables it needs on the path.
        requires: Condition on the host beyond the installed requirements.
        remote: Whether it runs on models of the host, which a preparation for offline use leaves out.
        extensions: The extensions it reads, any file if None.
        auto_extensions: The extensions that routing prefers it for, its claimants tried in registration order.
            Kept apart since a component that accepts every file should only win for the formats it is best at.
    """

    build: Callable[[Mapping[str, Any], Host], T]
    dependencies: tuple[str, ...] = ()
    executables: tuple[str, ...] = ()
    requires: Callable[[], bool] | None = None
    remote: bool = False
    extensions: frozenset[str] | None = None
    auto_extensions: frozenset[str] = frozenset()

    def available(self) -> bool:
        """Whether the requirements are installed and the condition holds."""
        return _installed(self.dependencies, self.executables) and (
            self.requires is None or self.requires()
        )


class Registry[R: Registration[Any]](dict[str, R]):
    """Registrations by id, in the order that routing tries them."""

    def available(self) -> dict[str, R]:
        """The registrations whose requirements are met, without importing any component."""
        return {
            name: registration
            for name, registration in self.items()
            if registration.available()
        }

    def route(self, filename: str, default: str, /) -> str:
        """The id of the first available registration that claims the extension of the file, else the default.

        Examples:
            >>> from exar.ingest.host import Host
            >>> build = lambda options, host: None
            >>> registry = Registry({
            ...     "pdf": Registration(build=build, auto_extensions=frozenset({".pdf"})),
            ...     "docx": Registration(build=build, auto_extensions=frozenset({".docx"}), dependencies=("missing_module",)),
            ...     "archive": Registration(build=build, auto_extensions=frozenset({".tar.gz"}), dependencies=("missing_module",)),
            ...     "compressed": Registration(build=build, auto_extensions=frozenset({".gz"})),
            ... })
            >>> registry.route("a.PDF", "text"), registry.route("a.docx", "text")
            ('pdf', 'text')
            >>> registry.route("archive.TAR.gz", "text"), registry.route("archive.gz", "text")
            ('text', 'compressed')
        """
        extension = match_extension(
            filename,
            frozenset().union(
                *(registration.auto_extensions for registration in self.values())
            ),
        )

        return next(
            (
                name
                for name, registration in self.items()
                if extension in registration.auto_extensions
                and registration.available()
            ),
            default,
        )
