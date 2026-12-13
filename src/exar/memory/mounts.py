"""Mounts, the folders that a `Mounted` memory and the file tools of `exar.tools.files` share, and the functions over them.

A `Mount` is a pure access record: a folder, how its files are rendered, which of them exist and which are hidden, and whether a memory may write it.
What a memory keeps per mount, such as its index and trust, lives in the memory.
Its methods are pure: `root` resolves the folder, `render` maps a path local to the mount to its address,
`canonical` finds the spelling that the disk holds, refusing symlinks, `excludes` and `hides` apply its globs, and `walk` lists the entries below a folder.
What spans mounts is a function over a sequence of them, so the same list serves a memory, tools, and a host that writes files itself:
`resolve` and `claim` find the mount and the local path that an address names, `narrow` those of a filter argument, and `targets` lists the mount points.
A tool takes `Mounts`, a sequence or a function of the run that returns one when the tool is called (`current`).
The functions `render` and `strip` map between an address and a path local to a target, for a host that addresses folders it mounts for no tool.
A remote store is mirrored into a local folder by the host, so every mount is a folder on disk.
A host that changes files itself opens folders with `open_folder` and `open_parent`, which follow no symlink, and writes and removes in them with `write_at` and `remove_at`.
"""

import errno
import os
import shutil
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
from stat import S_IMODE, S_ISDIR, S_ISLNK, S_ISREG
from typing import BinaryIO

from pydantic.json_schema import SkipJsonSchema

from .._shared.files import partial_name
from ..schema import serializable
from ..text import nfc
from ..typing import Decision

__all__ = [
    "MAX_FILE_BYTES",
    "Mount",
    "Mounts",
    "anchored",
    "canonical",
    "check_pattern",
    "claim",
    "current",
    "fold",
    "folds_case",
    "narrow",
    "open_beneath",
    "open_folder",
    "open_parent",
    "remove_at",
    "render",
    "resolve",
    "strip",
    "targets",
    "write_at",
]

_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC

MAX_FILE_BYTES = 8 * 1024**2
"""Largest file of a mount that a memory reads as a document and a search scans."""

_SIGILS = ("/", "~", "@")
"""What a path leads with that names a mount or the file system, so no implied mount takes it."""


@serializable
@dataclass(slots=True, frozen=True, kw_only=True)
class Mount:
    """A folder of files that memories and tools address, search, and read.

    The globs have the semantics of `PurePosixPath.full_match` on paths relative to the folder,
    where one without a slash matches a name at any depth, one with a slash is anchored at the folder, and a leading slash anchors a single name and one that leads with `!` re-includes what an earlier one matched.
    A path is matched with every folder above it, so a glob that matches a folder matches everything below it.

    Args:
        source: The folder where the files live.
        target: The mount point that the addresses of its files lead with, such as `/notes` or `~`, none if empty.
        implied: Whether it takes a relative path that leads with no target, which a mount without target does anyway.
        write: Whether writes of a memory are refused, need approval, or are allowed.
        include: Globs of the only entries that exist for memories and tools, every entry if empty, applied before `exclude`.
        exclude: Globs of the entries that do not exist for memories and tools, by default the hidden ones.
        hidden: Globs of the entries that tools skip unless they are asked to include what is ignored.

    Examples:
        >>> mount = Mount(source=Path("/notes"), target="/notes", hidden=("**/*.assets/**",))
        >>> mount.render("a.md"), mount.excludes(".git/config"), mount.hides("a.assets/b.png")
        ('/notes/a.md', True, True)
        >>> only = Mount(source=Path("/notes"), include=("*.md",))
        >>> only.excludes("a.md"), only.excludes("a.pdf")
        (False, True)
    """

    source: Path
    target: str = ""
    implied: bool = False
    write: Decision = "deny"
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = (".*",)
    hidden: tuple[str, ...] = ()

    def root(self) -> Path:
        """The folder, resolved."""
        return self.source.resolve()

    def render(self, local: str, /) -> str:
        """The address of a local path below the target, the inverse of `resolve`, see the function `render`."""
        return render(self.target, local)

    def implies(self, address: str, /) -> bool:
        """Whether an address that leads with no target is shorthand for a path of the mount."""
        return not self.target or (
            self.implied and bool(address) and not address.startswith(_SIGILS)
        )

    def excludes(self, local: str, /) -> bool:
        """Whether a local path does not exist for the tools, which no argument reveals.

        It exists if the `include` globs match it, any entry without them, and no `exclude` glob does.

        Examples:
            >>> mount = Mount(source=Path("/a"), exclude=("docs/*", "!docs/public"))
            >>> mount.excludes("docs/a.md"), mount.excludes("docs/public/a.md"), mount.excludes("a.md")
            (True, False, False)
        """
        return (bool(self.include) and not _within(self.include, local)) or _within(
            self.exclude, local
        )

    def hides(self, local: str, /) -> bool:
        """Whether a local path is skipped unless the tools are asked to include what is ignored."""
        return _within(self.hidden, local)

    def canonical(self, local: str, /) -> str | None:
        """The spelling of a local path as the folder holds it, see the function `canonical`."""
        return canonical(self.root(), local)

    def stat(self, local: str = "", /) -> os.stat_result | None:
        """The own stat of a local path, the folder itself by default, read through no symlink, or `None` when it names no addressable entry, a symlink counting as absent."""
        try:
            if not local:
                return os.stat(self.root())

            with open_parent(self.root(), local) as (folder, name):
                status = os.stat(name, dir_fd=folder, follow_symlinks=False)
        except OSError:
            return None

        return None if S_ISLNK(status.st_mode) else status

    def listdir(self, local: str = "", /) -> list[str]:
        """The names in a folder of the mount, none when it cannot be listed."""
        try:
            with open_folder(self.root(), local) as folder:
                return os.listdir(folder)
        except OSError:
            return []

    def read_bytes(
        self, local: str, check: Callable[[int], None] | None = None, /
    ) -> bytes:
        """The content of the regular file at a local path, opened through no symlink, see `open_beneath`.

        The `check` is called with the size of the opened file before it is read, to refuse one too large.
        Blocking.

        Raises:
            OSError: If the file is no longer a regular file below the folder.
        """
        with open_beneath(self.root(), local) as file:
            if check is not None:
                check(os.fstat(file.fileno()).st_size)

            return file.read()

    def walk(
        self,
        local: str = "",
        pattern: str | None = None,
        /,
        *,
        mounts: Sequence[Mount] = (),
        dirs: bool = False,
        prune: Callable[[str], bool] | None = None,
    ) -> Iterator[tuple[str, os.stat_result]]:
        """The entries below a folder of the mount, the folder itself by default, by path local to the mount and own stat, in path order.

        The files are listed, and the folders with `dirs`, without those that the mount excludes and without symlinks,
        since a symlink is an alias for a file that the mount was never asked about.
        The stat is handed on because the size and date of a listing come off exactly that stat.
        With the full list of mounts, entries owned by another mount are skipped, including entire nested trees.
        A directory matching `prune` is never entered and is listed with `dirs` even if the pattern misses it.
        A pattern is a glob with `{a,b}` alternatives that matches at any depth like `Path.rglob`, see `anchored`, matched against the paths relative to the folder.
        Every folder is opened relative to the one above it without following a symlink, so the walk never leaves the mount, even if a folder is swapped meanwhile,
        and a pattern that is absolute or has a `..` segment matches nothing, which `check_pattern` refuses up front.
        """
        globs = (
            None
            if pattern is None
            else [anchored(glob, deep=True) for glob in _alternatives(pattern)]
        )
        found: list[tuple[str, os.stat_result]] = []
        prefix = _prefix(local)
        check_owner = len(mounts) > 1

        def scan(folder: int, relative: str, /) -> None:
            try:
                names = os.listdir(folder)
            except OSError:
                return

            for name in sorted(names):
                path = relative + name
                entry = prefix + path

                if check_owner:
                    owner = resolve(mounts, self.render(entry))

                    if owner is None or owner[0] is not self:
                        continue

                try:
                    status = os.stat(name, dir_fd=folder, follow_symlinks=False)
                except OSError:
                    continue

                is_dir = S_ISDIR(status.st_mode)

                if not (is_dir or S_ISREG(status.st_mode)):
                    continue

                if is_dir and _matched(self.exclude, PurePosixPath(entry)):
                    continue

                pruned = is_dir and prune is not None and prune(entry)

                if (
                    (dirs or not is_dir)
                    and (
                        pruned
                        or globs is None
                        or any(PurePosixPath(path).full_match(glob) for glob in globs)
                    )
                    and not self.excludes(entry)
                ):
                    found.append((entry, status))

                if not is_dir or pruned:
                    continue

                try:
                    below = os.open(name, _FLAGS | os.O_DIRECTORY, dir_fd=folder)
                except OSError:
                    continue

                try:
                    scan(below, f"{path}/")
                finally:
                    os.close(below)

        try:
            with open_folder(self.root(), local) as folder:
                scan(folder, "")
        except OSError:
            return

        yield from found


type Mounts = Sequence[Mount] | SkipJsonSchema[Callable[[], Sequence[Mount]]]
"""The mounts of a tool, a sequence, which serializes, or a function of the run, such as the workspaces of its user."""


def current(mounts: Mounts, /) -> Sequence[Mount]:
    """The mounts as they are now, those a function of the run returns.

    Examples:
        >>> mounts = [Mount(source=Path("/notes"))]
        >>> current(mounts) == current(lambda: mounts) == mounts
        True
    """
    return mounts if isinstance(mounts, Sequence) else mounts()


def _prefix(local: str, /) -> str:
    """The folder that a name is appended to, empty for the mount itself."""
    return f"{local}/" if local else ""


def check_pattern(pattern: str | None, /) -> None:
    """Refuses a glob that could reach beyond the folder it is matched in.

    Raises:
        ValueError: If the pattern is absolute or has a `..` segment.

    Examples:
        >>> check_pattern("docs/**/*.md")
        >>> check_pattern("../*")
        Traceback (most recent call last):
        ValueError: The pattern '../*' must be relative and must not contain '..'.
    """
    if pattern is None:
        return

    path = PurePosixPath(pattern)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            f"The pattern {pattern!r} must be relative and must not contain '..'."
        )


def render(target: str, local: str, /) -> str:
    """The address of a local path below a target, the bare target for an empty path, the path itself without target.

    Examples:
        >>> render("~", "x.md"), render("~", ""), render("", "x.md")
        ('~/x.md', '~', 'x.md')
    """
    if not target:
        return local

    return f"{target}/{local}" if local else target


def strip(target: str, address: str, /) -> str | None:
    """The local remainder of an address that leads with a target, empty for the bare target, else `None`, the inverse of `render`.

    Examples:
        >>> strip("~", "~/x.md"), strip("~", "~"), strip("~", "~x/y.md"), strip("", "x.md")
        ('x.md', '', None, None)
    """
    if not target:
        return None

    if address == target:
        return ""

    head = f"{target}/"

    return address.removeprefix(head) if address.startswith(head) else None


def claim(mounts: Sequence[Mount], raw: str, /) -> tuple[Mount, str] | None:
    """The mount that claims an address by the longest target, and the local remainder, empty for a bare target.

    Examples:
        >>> mounts = [Mount(source=Path("/a"), target="~"), Mount(source=Path("/b"), target="@team")]
        >>> claim(mounts, "@team/x.md") == (mounts[1], "x.md"), claim(mounts, "x.md")
        (True, None)
    """
    claims = (
        (mount, local)
        for mount in mounts
        if (local := strip(mount.target, raw)) is not None
    )

    return max(claims, key=lambda found: len(found[0].target), default=None)


def resolve(mounts: Sequence[Mount], raw: str, /) -> tuple[Mount, str] | None:
    """The mount an address names and its local path, one that leads with no target falling back to the first mount that implies it.

    The address is folded to Unicode NFC, the funnel every path passes through,
    so a decomposed spelling still resolves to the canonically named file.

    Examples:
        >>> mounts = [Mount(source=Path("/a"), target="~", implied=True), Mount(source=Path("/b"), target="@team")]
        >>> resolve(mounts, "x.md") == (mounts[0], "x.md"), resolve(mounts, "@team/x.md") == (mounts[1], "x.md")
        (True, True)
        >>> resolve(mounts, "@ghost/x.md"), resolve(mounts, "/etc/x")
        (None, None)
    """
    raw = nfc(raw)
    claimed = claim(mounts, raw)

    if claimed is not None and claimed[1]:
        return claimed

    return next(((mount, raw) for mount in mounts if mount.implies(raw)), None)


def narrow(
    mounts: Sequence[Mount], raw: str | None, /
) -> tuple[Sequence[Mount], str | None]:
    """Narrows the mounts to the one that a filter argument, such as a glob, leads with the mount point of.

    The remainder is `None` for a bare target.
    Without a known mount point the mounts and the argument pass through, so an unprefixed filter spans every mount.
    The argument is folded to Unicode NFC like every path.

    Examples:
        >>> mounts = [Mount(source=Path("/a"), target="~"), Mount(source=Path("/b"), target="@team")]
        >>> narrow(mounts, "~/reports") == ([mounts[0]], "reports"), narrow(mounts, "reports") == (mounts, "reports")
        (True, True)
    """
    if not raw:
        return mounts, raw

    raw = nfc(raw)
    claimed = claim(mounts, raw)

    if claimed is None:
        return mounts, raw

    mount, local = claimed

    return [mount], local or None


def targets(mounts: Sequence[Mount], /) -> list[str]:
    """The targets that an address may lead with, none for a mount without one.

    Examples:
        >>> targets([Mount(source=Path("/a"), target="~"), Mount(source=Path("/b"))])
        ['~']
    """
    return [mount.target for mount in mounts if mount.target]


def anchored(glob: str, /, *, deep: bool = False) -> str:
    """The glob as `PurePosixPath.full_match` takes it, where one without a slash matches a name at any depth and one with a slash is anchored at the folder, unless it is `deep`.

    Examples:
        >>> anchored("*.md"), anchored("docs/*.md"), anchored("/a.md")
        ('**/*.md', 'docs/*.md', 'a.md')
        >>> anchored("docs/*.md", deep=True)
        '**/docs/*.md'
    """
    return f"**/{glob}" if deep or "/" not in glob else glob.removeprefix("/")


def _alternatives(glob: str, /) -> list[str]:
    """The globs that the `{a,b}` groups of a glob stand for.

    Examples:
        >>> _alternatives("*.{xml,md}"), _alternatives("{a,b}/{c,d}")
        (['*.xml', '*.md'], ['a/c', 'a/d', 'b/c', 'b/d'])
    """
    end = glob.find("}")
    start = glob.rfind("{", 0, end) if end >= 0 else -1

    if start < 0:
        return [glob]

    return [
        expanded
        for option in glob[start + 1 : end].split(",")
        for expanded in _alternatives(glob[:start] + option + glob[end + 1 :])
    ]


def _matched(patterns: Sequence[str], path: PurePosixPath, /) -> bool:
    """Whether the last glob that matches a path excludes it, which one that leads with `!` does not."""
    matched = False

    for pattern in patterns:
        negated = pattern.startswith("!")

        if path.full_match(anchored(pattern.removeprefix("!"))):
            matched = not negated

    return matched


def _within(patterns: Sequence[str], local: str, /) -> bool:
    """Whether the globs match a path or a folder above it."""
    path = PurePosixPath(local)

    return bool(patterns) and any(
        _matched(patterns, folder) for folder in (path, *path.parents) if folder.parts
    )


def fold(name: str, /) -> str:
    return nfc(name).casefold()


@dataclass(slots=True, frozen=True)
class _Device:
    """A mounted file system by its device number, with a folder on it to probe, which the cache ignores."""

    number: int
    directory: Path = field(compare=False)


@lru_cache(maxsize=64)
def _folds(device: _Device, /) -> bool:
    """Whether the file system of the device folds case, probed once per device, which is as many as are mounted."""
    for candidate in (device.directory, *device.directory.parents):
        swapped = (
            candidate.with_name(candidate.name.swapcase())
            if candidate.name
            else candidate
        )

        if swapped == candidate:
            continue

        try:
            return swapped.samefile(candidate)
        except OSError:
            return False

    return False


def folds_case(directory: Path, /) -> bool:
    """Whether the file system holding a folder treats names that differ in case as one.

    Probed once per device, read-only: the nearest existing ancestor whose name has a case is looked up under its swapped spelling,
    which a case-insensitive file system such as macOS or Windows resolves to the same inode.
    Every later call costs one `stat`, however many folders ask.
    """
    for candidate in (directory, *directory.parents):
        try:
            device = candidate.stat().st_dev
        except OSError:
            continue

        return _folds(_Device(device, candidate))

    return False


def canonical(root: Path, local: str, /) -> str | None:
    """The spelling of a local path as the disk holds it, the one place where a spelling becomes an identity.

    `..` segments are folded away and each existing segment is respelled on a file system that folds case,
    since `A.md` opens `a.md` there, so the name that a glob is asked about is the file that the operation would touch.
    A missing segment keeps its spelling, so does every segment of a folder that is missing itself.
    It is `None` if the path leaves the folder, is the folder itself, which names no entry,
    or passes through a symlink, which is an alias that the mount was never asked about and is never followed.
    Every folder is opened relative to the one above it, so no symlink is followed, not even one swapped in meanwhile.
    """
    root = root.resolve()
    absolute = Path(os.path.normpath(root / local))

    if not absolute.is_relative_to(root) or absolute == root:
        return None

    parts = absolute.relative_to(root).parts
    folds = folds_case(root)
    spelled: list[str] = []

    try:
        folder = os.open(root, _FLAGS | os.O_DIRECTORY)
    except FileNotFoundError:
        return "/".join(parts)

    try:
        for index, part in enumerate(parts):
            if folds:
                key = fold(part)
                part = next(
                    (name for name in os.listdir(folder) if fold(name) == key), part
                )

            spelled.append(part)

            try:
                status = os.stat(part, dir_fd=folder, follow_symlinks=False)
            except FileNotFoundError:
                spelled.extend(parts[index + 1 :])

                break

            if S_ISLNK(status.st_mode):
                return None

            if index + 1 < len(parts):
                below = os.open(part, _FLAGS | os.O_DIRECTORY, dir_fd=folder)
                os.close(folder)
                folder = below
    except OSError:
        return None
    finally:
        os.close(folder)

    return "/".join(spelled)


def open_beneath(root: Path, local: str, /) -> BinaryIO:
    """Opens the regular file at a local path below a folder for reading, following no symlink in any of its segments.

    Each folder is opened relative to the one above it, so a segment swapped for a symlink meanwhile is refused too,
    and the file is opened without blocking and checked to be regular, so a FIFO or a device never stalls the reader.

    Raises:
        OSError: If a segment is missing or a symlink (`ELOOP`), the path leaves the folder (`EINVAL`),
            or the file is no regular file (`EINVAL`).

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     _ = Path(folder, "a.txt").write_text("hi")
        ...     with open_beneath(Path(folder), "a.txt") as file:
        ...         file.read()
        b'hi'
    """
    with open_parent(root, local) as (folder, name):
        handle = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
            dir_fd=folder,
        )

    try:
        if not S_ISREG(os.fstat(handle).st_mode):
            raise OSError(errno.EINVAL, "The path does not name a regular file", local)

        os.set_blocking(handle, True)

        return os.fdopen(handle, "rb")
    except BaseException:
        os.close(handle)
        raise


@contextmanager
def open_folder(
    root: Path, local: str = "", /, *, create: bool = False
) -> Generator[int]:
    """Opens the folder at a local path, the folder itself by default, without following its directory symlinks.

    Raises:
        OSError: If a segment is missing, no folder, or a symlink (`ELOOP`), or the path leaves the folder (`EINVAL`).
    """
    parts = PurePosixPath(local).parts

    if any(part in ("/", ".", "..") for part in parts):
        raise OSError(
            errno.EINVAL, "The path does not name a folder below the folder", local
        )

    folder = os.open(root, _FLAGS | os.O_DIRECTORY)

    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, dir_fd=folder)
                except FileExistsError:
                    pass

            below = os.open(part, _FLAGS | os.O_DIRECTORY, dir_fd=folder)
            os.close(folder)
            folder = below

        yield folder
    finally:
        os.close(folder)


@contextmanager
def open_parent(
    root: Path, local: str, /, *, create: bool = False
) -> Generator[tuple[int, str]]:
    """Opens the parent of a local path without following its directory symlinks, with the name of the path in it."""
    parts = PurePosixPath(local).parts

    if not parts or any(part in ("/", "..") for part in parts):
        raise OSError(
            errno.EINVAL, "The path does not name a file below the folder", local
        )

    with open_folder(root, "/".join(parts[:-1]), create=create) as folder:
        yield folder, parts[-1]


def write_at(folder: int, name: str, data: bytes, /) -> None:
    """Replaces or creates a file of an open folder durably and atomically through a partial file, which `is_partial` recognizes if an interruption leaves it.

    A regular file at the name keeps its permissions and a symlink is replaced rather than written through.
    The caller syncs the folder with `os.fsync` once it has changed everything it needs to.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as root, open_folder(Path(root)) as folder:
        ...     write_at(folder, "a.txt", b"hi")
        ...     write_at(folder, "a.txt", b"ho")
        ...     os.listdir(folder), Path(root, "a.txt").read_bytes()
        (['a.txt'], b'ho')
    """
    try:
        status = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        mode = None
    else:
        mode = S_IMODE(status.st_mode) if S_ISREG(status.st_mode) else None

    partial = partial_name()
    descriptor = os.open(
        partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=folder
    )

    try:
        with os.fdopen(descriptor, "wb") as file:
            if mode is not None:
                os.fchmod(file.fileno(), mode)

            _ = file.write(data)
            file.flush()
            os.fsync(file.fileno())

        os.rename(partial, name, src_dir_fd=folder, dst_dir_fd=folder)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(partial, dir_fd=folder)


def remove_at(folder: int, name: str, /) -> None:
    """Removes a file, a symlink, or a whole tree of an open folder, tolerating its absence and following no symlink.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as root, open_folder(Path(root)) as folder:
        ...     os.mkdir("d", dir_fd=folder)
        ...     remove_at(folder, "d")
        ...     remove_at(folder, "d")
        ...     os.listdir(folder)
        []
    """
    with suppress(FileNotFoundError):
        if S_ISDIR(os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode):
            shutil.rmtree(name, dir_fd=folder)
        else:
            os.unlink(name, dir_fd=folder)
