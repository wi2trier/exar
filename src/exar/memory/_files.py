"""Files of mounted folders as documents with frontmatter metadata."""

import errno
import os
import stat
import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from copy import replace
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Annotated, Protocol, Self

import anyio
import anyio.to_thread

from .._shared.aio import gather
from ..errors import Conflict, Refused
from ..schema import Derived, Family, Open, PythonOnly, serializable
from ..typing import (
    Add,
    Edit,
    Hit,
    JsonEntry,
    Measure,
    Remove,
    Update,
    WritableMemory,
)
from ._common import authorize_changes, digest, fuse, search_entries, word_coverage
from ._document import Document
from ._in_memory import InMemory
from .mounts import (
    MAX_FILE_BYTES,
    Mount,
    open_parent,
    remove_at,
    resolve,
    targets,
    write_at,
)

__all__ = ["Index", "Mounted"]

_WRITING = threading.Lock()
"""Serializes the checks and the writes of every file memory, so concurrent changes cannot overwrite each other."""


class Index(WritableMemory[str, Document], Protocol):
    """The memory that searches the documents of a mount for a `Mounted` memory, which keeps it in sync by file key and so needs its keys."""

    async def keys(self, /) -> Collection[str]:
        """Keys of all documents."""
        ...


@dataclass(slots=True, frozen=True, kw_only=True)
class _File:
    """A file by its path local to its mount with its modification time, change time, and size.

    The first and the last change with its content, the change time also with its permissions.
    """

    local: str
    mtime_ns: int
    ctime_ns: int
    size: int

    @classmethod
    def of(cls, local: str, status: os.stat_result, /) -> Self:
        return cls(
            local=local,
            mtime_ns=status.st_mtime_ns,
            ctime_ns=status.st_ctime_ns,
            size=status.st_size,
        )


@dataclass(slots=True, frozen=True, kw_only=True)
class _Indexed:
    """What an index holds of a file, its stat is None if it was read back from the index."""

    file: _File | None
    digest: JsonEntry


@serializable
@dataclass(slots=True, eq=False, kw_only=True)
class Mounted:
    """Files of mounted folders, keyed by their address, the target of their mount joined with their relative path.

    Entries that a mount excludes, such as hidden files and folders by default, are left out and refused as keys,
    as are files that are no UTF-8 text and symlinks, and files larger than 8 MiB are left out of the keys and reads.
    A write changes one file, which its mount allows, denies, or asks the approver for, see `write`.
    Searching fuses the results of every mount by reciprocal rank fusion weighted by trust.
    An index is synced before each search: files whose size, modification time, or change time changed are read,
    those whose digest of text and metadata changed are written to the index with the digest in their metadata,
    and the entries of deleted files are removed.
    A new process reads the keys and digests back from the index,
    so an unchanged mount is not indexed again and files deleted meanwhile are removed.
    The same mounts serve the file tools of `exar.tools.files`.
    It remembers what the indexes hold of their files, so it is no frozen value to `dataclasses.replace`.

    Args:
        mounts: The folders, such as one with the target `/notes` or `~`.
        measure: Scores the documents of mounts without index, the share of the words of the query by default.
        indexes: Searches the documents of the mounts by target, which keeps them in sync by file key,
            such as an `InMemory` or any other `Index` of Python code,
            the measure scores every document of a mount without one.
        trust: Weights of the mounts by target when fusing search results, such as 1 for curated and 0.5 for generated knowledge, 1 if missing.
        name: Name of the memory in the actions of writes to mounts whose write mode is `"ask"`,
            which the approver of the run answers (`exar.agents.approval`).

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> memory = Mounted(mounts=[Mount(source=Path(tempfile.mkdtemp()), target="/notes", write="allow")])
        >>> change = Update(key="/notes/sky.md", value=Document(text="The sky is blue"), reason="seen")
        >>> _ = anyio.run(memory.write, [change])
        >>> [hit.key for hit in anyio.run(memory.search, "sky")]
        ['/notes/sky.md']
    """

    mounts: Sequence[Mount]
    measure: PythonOnly[Measure] = word_coverage
    indexes: Mapping[str, Annotated[Index, Open(Family("index", (InMemory,)))]] = field(
        default_factory=dict
    )
    trust: Mapping[str, float] = field(default_factory=dict)
    name: str = "memory"
    _known: Derived[dict[str, dict[str, _Indexed]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _skipped: Derived[dict[str, dict[str, _File]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _locks: Derived[dict[str, anyio.Lock]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def key_type(self) -> type[str]:
        """Files are keyed by their address."""
        return str

    def _locate(self, key: str, /) -> tuple[Mount, str]:
        """The mount of a key and the path of its file local to it, as the folder spells it.

        Raises:
            ValueError: If the key lies in no mount, leaves its folder, or names an excluded file or folder.
        """
        resolved = resolve(self.mounts, key)

        if resolved is None:
            raise ValueError(
                f"{key!r} lies in no mount of {', '.join(targets(self.mounts))}"
            )

        mount, local = resolved
        found = mount.canonical(local)

        if found is None:
            raise ValueError(f"{key!r} names no file of the mount {mount.target!r}")

        if mount.excludes(local) or mount.excludes(found):
            raise ValueError(
                f"{key!r} names an excluded file of the mount {mount.target!r}"
            )

        return mount, found

    def _mount(self, target: str, /) -> Mount:
        """The mount of a target.

        Raises:
            ValueError: If no mount has the target.
        """
        for mount in self.mounts:
            if mount.target == target:
                return mount

        raise ValueError(f"{target!r} is no mount of {', '.join(targets(self.mounts))}")

    def _files(self, mount: Mount) -> dict[str, _File]:
        """The files of a mount by key, leaving out those too large to read as documents."""
        return {
            mount.render(local): _File.of(local, status)
            for local, status in mount.walk(mounts=self.mounts)
            if status.st_size <= MAX_FILE_BYTES
        }

    def _scan(self, prefix: str | None) -> list[str]:
        return [
            key
            for mount in self.mounts
            for key in self._files(mount)
            if prefix is None or PurePosixPath(key).is_relative_to(prefix)
        ]

    async def keys(self, prefix: str | None = None, /) -> list[str]:
        """Keys of all files, or of those below a prefix."""
        return await anyio.to_thread.run_sync(self._scan, prefix)

    async def read(self, keys: Collection[str], /) -> dict[str, Document]:
        """Reads the documents of the keys, leaving out missing files.

        Raises:
            ValueError: If a key lies in no mount.
        """
        sources = {key: self._locate(key) for key in keys}

        return await anyio.to_thread.run_sync(_load, sources)

    async def write(
        self,
        changes: Iterable[Edit[str, Document]],
        /,
        *,
        expected: Mapping[str, Document] | None = None,
    ) -> Sequence[Edit[str, Document]]:
        """Writes, replaces, or deletes one file, which the write mode of its mount allows, denies, or asks the approver for.

        Each call changes one file, so the change is applied entirely or not at all.
        The approver is shown the address that the key resolves to.
        Under a lock of the process, the file and the expected documents must be unchanged since before the approval.
        An addition never replaces a file, and the key of an addition is the path of the file.

        Raises:
            ValueError: If an addition has no key or a key lies in no mount.
            exar.errors.Refused: If there is not exactly one change or the mount refuses it.
            exar.errors.Conflict: If an addition exists, or the file or the expected documents changed since the approval.
        """
        changes = tuple(changes)

        if len(changes) != 1:
            raise Refused("Mounted files change one by one, call once per file")

        (change,) = changes

        if change.key is None:
            raise ValueError("Additions to files need a key")

        mount, local = self._locate(change.key)
        stamp = _stamp(mount.root(), local)
        sources = {key: self._locate(key) for key in expected or {}}
        await authorize_changes(
            changes, lambda _: mount.write, self.name, [mount.render(local)]
        )
        await anyio.to_thread.run_sync(
            _commit, mount.root(), local, stamp, change, sources, dict(expected or {})
        )

        return list(changes)

    async def sync(self, target: str, /) -> Sequence[Edit[str, Document]]:
        """Writes the changed documents of the mount with a target to its index and returns the changes.

        Raises:
            ValueError: If no mount has the target.
        """
        mount = self._mount(target)

        async with self._locks.setdefault(target, anyio.Lock()):
            if (index := self.indexes.get(target)) is None:
                return []

            if (known := self._known.get(target)) is None:
                stored = await index.read(await index.keys())
                known = self._known.setdefault(
                    target,
                    {
                        key: _Indexed(file=None, digest=document.meta.get("digest"))
                        for key, document in stored.items()
                    },
                )

            skipped = self._skipped.get(target, {})
            files = await anyio.to_thread.run_sync(self._files, mount)
            stale = {
                key: (mount, file.local)
                for key, file in files.items()
                if (key not in known or known[key].file != file)
                and skipped.get(key) != file
            }
            plan = _plan(
                known, files, stale, await anyio.to_thread.run_sync(_load, stale)
            )
            changes = await index.write(plan.items) if plan.items else []

            for key in plan.gone:
                del known[key]

            known.update(plan.indexed)
            self._skipped[target] = {
                key: file
                for key, file in (skipped | plan.skipped).items()
                if files.get(key) == file
            }

            return changes

    async def search(self, *queries: str, limit: int = 10) -> list[Hit[str, Document]]:
        """Searches every mount and fuses their results by reciprocal rank fusion weighted by trust."""

        async def search_mount(mount: Mount) -> Sequence[Hit[str, Document]]:
            if (index := self.indexes.get(mount.target)) is None:
                documents = await anyio.to_thread.run_sync(
                    lambda: _load(
                        {
                            key: (mount, file.local)
                            for key, file in self._files(mount).items()
                        }
                    )
                )

                return await search_entries(
                    documents, queries, str, self.measure, limit
                )

            await self.sync(mount.target)

            return await index.search(*queries, limit=limit)

        rankings = await gather(search_mount, self.mounts)

        return fuse(
            rankings,
            weights=[self.trust.get(mount.target, 1.0) for mount in self.mounts],
            limit=limit,
        )


_SKIPPED = frozenset(
    {errno.EACCES, errno.EFBIG, errno.EINVAL, errno.ELOOP, errno.ENOTDIR, errno.EPERM}
)
"""The errors of reading a file that last until it changes, unlike a transient one such as `EIO` or `EMFILE`."""


def _check_size(size: int, /) -> None:
    if size > MAX_FILE_BYTES:
        raise OSError(errno.EFBIG, f"The file is larger than {MAX_FILE_BYTES} bytes")


def _load(sources: Mapping[str, tuple[Mount, str]]) -> dict[str, Document]:
    """The documents of files by key, each file by its mount and path local to it.

    Files that are missing, symlinks, no regular files, unreadable, too large, or no UTF-8 text are left out.

    Raises:
        OSError: If a read fails for a reason that may pass, such as `EIO`.
    """
    documents: dict[str, Document] = {}

    for key, (mount, local) in sources.items():
        try:
            documents[key] = Document.parse(
                mount.read_bytes(local, _check_size).decode()
            )
        except FileNotFoundError, UnicodeDecodeError:
            continue
        except OSError as error:
            if error.errno not in _SKIPPED:
                raise

    return documents


@dataclass(slots=True, frozen=True, kw_only=True)
class _SyncPlan:
    """The changes that bring an index up to date with its files and what it then knows of them."""

    items: list[Edit[str, Document]]
    gone: list[str]
    indexed: dict[str, _Indexed]
    skipped: dict[str, _File]


def _plan(
    known: Mapping[str, _Indexed],
    files: Mapping[str, _File],
    stale: Mapping[str, tuple[Mount, str]],
    documents: Mapping[str, Document],
) -> _SyncPlan:
    """Plans the updates of the documents whose digest changed and the removal of files that are gone or no text."""
    digests = {key: digest(document.dump()) for key, document in documents.items()}
    gone = [
        key
        for key in known
        if key not in files or (key in stale and key not in documents)
    ]
    items: list[Edit[str, Document]] = [
        Update(
            key=key,
            value=replace(document, meta=document.meta | {"digest": digests[key]}),
            reason="The file changed",
        )
        for key, document in documents.items()
        if key not in known or known[key].digest != digests[key]
    ]
    items.extend(
        Remove(key=key, reason="The file was deleted or is no text") for key in gone
    )

    return _SyncPlan(
        items=items,
        gone=gone,
        indexed={
            key: _Indexed(file=files[key], digest=digests[key]) for key in documents
        },
        skipped={key: files[key] for key in stale if key not in documents},
    )


def _stamp(root: Path, local: str, /) -> _File | None:
    """The stamp of the file at a local path read through no symlink, None if it or its folder is missing."""
    try:
        with open_parent(root, local) as (folder, name):
            return _File.of("", os.stat(name, dir_fd=folder, follow_symlinks=False))
    except OSError as error:
        if error.errno not in _MOVED:
            raise

        return None


def _commit(
    root: Path,
    local: str,
    stamp: _File | None,
    change: Edit[str, Document],
    sources: Mapping[str, tuple[Mount, str]],
    expected: Mapping[str, Document],
) -> None:
    """Writes or removes a file if it still has the stamp of its approval and the expected documents are unchanged.

    Folders are created only for a file that was missing at the approval.

    Raises:
        exar.errors.Conflict: If the file, its folders, or the documents changed, an addition exists, or the path is a folder.
    """
    with _WRITING:
        if _load(sources) != expected:
            raise Conflict("The documents changed while the change awaited approval")

        try:
            with open_parent(
                root, local, create=stamp is None and not isinstance(change, Remove)
            ) as (folder, name):
                _commit_at(folder, name, stamp, change)
        except OSError as error:
            if error.errno not in _MOVED:
                raise

            # A file missing at the approval, whose folder is missing too, is removed already.
            if stamp is None and isinstance(change, Remove):
                return

            raise Conflict(
                f"{change.key!r} changed while it awaited approval"
            ) from error


_MOVED = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})
"""Errors of opening a folder that was removed or replaced by a file or symlink."""


def _commit_at(
    folder: int, name: str, stamp: _File | None, change: Edit[str, Document], /
) -> None:
    """Writes or removes a file of an open folder if it still has the stamp of its approval."""
    try:
        status = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        status = None

    current = None if status is None else _File.of("", status)

    if current != stamp or (status is not None and stat.S_ISLNK(status.st_mode)):
        raise Conflict(f"{change.key!r} changed while it awaited approval")

    if status is not None and stat.S_ISDIR(status.st_mode):
        raise Conflict(f"{change.key!r} is a folder")

    if isinstance(change, Add) and stamp is not None:
        raise Conflict(f"{change.key!r} exists already")

    if isinstance(change, Remove):
        remove_at(folder, name)
    else:
        write_at(folder, name, change.value.dump().encode())

    os.fsync(folder)
