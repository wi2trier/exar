"""The subprocess runner.

`run` stops a child at the time, CPU, memory, file size, and output of its `ProcessLimits`,
and `require` checks that a binary is installed, so a tool that needs one fails when it is built and not on every call.
"""

import contextlib
import functools
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import anyio
from anyio.abc import ByteReceiveStream, ByteSendStream, Process
from pydantic import JsonValue
from pydantic_core import from_json

from ._shared.aio import gather, shielded, task_group

__all__ = [
    "DEFAULT_LIMITS",
    "OutputTooLarge",
    "ProcessLimits",
    "SubprocessError",
    "SubprocessResult",
    "require",
    "run",
    "sanitized_env",
]


@lru_cache(maxsize=64)
def require(binary: str, /) -> str:
    """The path of an installed binary, looked up once per process unless it is missing.

    Raises:
        FileNotFoundError: If the binary is not on the `PATH`.

    Examples:
        >>> require("exar-missing-binary")
        Traceback (most recent call last):
        FileNotFoundError: exar-missing-binary is not installed
    """
    if (path := shutil.which(binary)) is None:
        raise FileNotFoundError(f"{binary} is not installed")

    return path


@dataclass(slots=True, frozen=True, kw_only=True)
class ProcessLimits:
    """What a subprocess may consume before it is stopped, each unlimited for ``None``."""

    timeout: float | None = 30.0
    """Seconds of wall time."""

    cpu: int | None = 30
    """Seconds of CPU time, enforced by the kernel as ``RLIMIT_CPU``."""

    memory: int | None = 4 * 1024**3
    """Bytes of address space, enforced as ``RLIMIT_AS``, except on macOS, which refuses to set it."""

    files: int | None = None
    """Bytes of any one file the child writes, enforced as ``RLIMIT_FSIZE``, past which a write fails and the child is killed."""

    output: int | None = 16 * 1024**2
    """Bytes of standard output the parent buffers, past which the child is killed."""

    def command(self, args: Sequence[str]) -> list[str]:
        """*args* run through `sh`, which sets the kernel limits and then becomes the command.

        A shell sets them rather than a ``preexec_fn``, which would run Python
        between fork and exec in a threaded process and could deadlock on a lock
        another thread held at the fork.  A limit the shell fails to set, such as
        one a seccomp filter denies, stops it with the code 125, which wrappers
        such as `env` and `timeout` exit with for their own failure, and the
        shell's message, so the command never runs without it.

        Examples:
            >>> ProcessLimits(cpu=2, memory=None, files=1024).command(["jq", "."])
            ['/bin/sh', '-c', 'ulimit -t 2 || exit 125; ulimit -f 2 || exit 125; unset PWD OLDPWD SHLVL; exec "$@"', 'sh', 'jq', '.']
        """
        memory = (
            None if self.memory is None or sys.platform == "darwin" else self.memory
        )
        # `ulimit -v` counts KiB, while `ulimit -f` counts the blocks of 512 bytes POSIX
        # specifies, which the bash 3.2 of macOS reads as KiB, doubling the limit there.
        settings = [
            f"ulimit -{flag} {value} || exit 125"
            for flag, value in (
                ("t", self.cpu),
                ("v", None if memory is None else max(memory // 1024, 1)),
                ("f", None if self.files is None else max(self.files // 512, 1)),
            )
            if value is not None
        ]

        # The variables a shell exports of its own, which the command must not see.
        script = "; ".join([*settings, "unset PWD OLDPWD SHLVL", 'exec "$@"'])

        return ["/bin/sh", "-c", script, "sh", *args]


DEFAULT_LIMITS = ProcessLimits()
"""The limits of a call that names none, shared since they are frozen."""


@dataclass(slots=True, frozen=True, kw_only=True)
class SubprocessResult:
    """Captured output of a completed subprocess."""

    stdout: bytes
    stderr: bytes
    returncode: int

    @property
    def stderr_text(self) -> str:
        """Decode stderr as UTF-8."""
        return self.stderr.decode("utf-8", errors="replace")

    def stdout_ndjson(self) -> Iterator[JsonValue]:
        """Parse stdout as newline-delimited JSON (one object per line).

        Split on the raw bytes rather than on decoded text: a large result
        set would otherwise be copied twice at full size, and ``str`` splits on
        more separators than JSON treats as line breaks.
        """
        for line in self.stdout.splitlines():
            if line.strip():
                yield from_json(line)


class SubprocessError(Exception):
    """Raised when a subprocess exits with an unexpected return code."""

    def __init__(
        self,
        result: SubprocessResult,
    ) -> None:
        self.result = result
        super().__init__(
            f"Subprocess exited with code {result.returncode}\n"
            f"stderr: {result.stderr_text}"
        )


class OutputTooLarge(Exception):
    """Raised when a subprocess writes more than `ProcessLimits.output` bytes, after it is killed."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"output exceeds {limit} bytes")


_CHUNK = 64 * 1024
_STDERR_BYTES = 64 * 1024
"""Bytes of standard error kept, the rest is read and dropped so the child never blocks on it."""


def _kill(proc: Process, *, group: bool) -> None:
    """Kill a child, with the process group it leads if *group*, so its own children die too.

    The group is killed even once the child exited, since a child of its own may still hold its output,
    and the id of a group is not reused while any member of it lives.
    """
    # macOS refuses with EPERM once only the exited leader is left.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if group:
            os.killpg(proc.pid, signal.SIGKILL)
        elif proc.returncode is None:
            proc.kill()


async def _feed(stream: ByteSendStream | None, data: bytes | None) -> None:
    """Write *data* to the child and close its input, which a child that stopped reading may refuse."""
    if stream is None:
        return

    try:
        async with stream:
            if data:
                await stream.send(data)

    except anyio.BrokenResourceError, BrokenPipeError, ConnectionResetError:
        pass


async def _collect(
    stream: ByteReceiveStream | None,
    limit: int | None,
    *,
    overflow: Callable[[], None] | None = None,
) -> tuple[bytes, bool]:
    """The first *limit* bytes of *stream* and whether it held more.

    Past *limit*, *overflow* is called and reading stops, or without one the
    rest is read and dropped, so the child never blocks on a full pipe.
    """
    if stream is None:
        return b"", False

    buffer = bytearray()
    overflowed = False

    async for chunk in stream:
        kept = chunk if limit is None else chunk[: max(limit - len(buffer), 0)]
        buffer += kept

        if len(kept) < len(chunk):
            overflowed = True

            if overflow is not None:
                overflow()
                break

    return bytes(buffer), overflowed


async def run(
    args: Sequence[str | Path],
    *,
    stdin: bytes | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str],
    allowed_returncodes: Container[int] = (),
    limits: ProcessLimits = DEFAULT_LIMITS,
    own_group: bool = True,
) -> SubprocessResult:
    """Run a CLI command asynchronously and capture its output.

    The child is killed when the call fails, times out, is cancelled, or the output overflows,
    as a whole process group if it leads one of its own.
    At most `limits.output` bytes of standard output are buffered and the
    first 64 KiB of standard error are kept.

    Args:
        args: Command and arguments.
        stdin: Bytes to pipe to stdin.
        cwd: Working directory.
        env: Environment of the child, which gets exactly this, such as `sanitized_env()`.
        allowed_returncodes: Return codes besides 0 that are acceptable,
            such as 1 of rg for "no matches".
        limits: Time, CPU, memory, and output the child may use.
        own_group: Whether the child leads a process group of its own, killed with its children.
            Otherwise it joins the group of the caller and is killed alone,
            such as in a worker of `exar.ingest.executors.ProcessPool`, whose group dies with the worker,
            so the child never outlives a worker that is killed.

    Raises:
        TimeoutError: If the child outlives `limits.timeout`, after it is killed.
        OutputTooLarge: If it writes more than `limits.output` bytes, after it is killed.
        SubprocessError: If it exits with a code other than 0 and those of `allowed_returncodes`.
    """
    proc = await anyio.open_process(
        limits.command([str(a) for a in args]),
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        cwd=cwd,
        env=env,
        # Not `process_group`, which uvloop rejects.
        start_new_session=own_group,
    )

    try:
        with anyio.fail_after(limits.timeout):
            async with task_group() as group:
                group.start_soon(_feed, proc.stdin, stdin)
                (stdout, overflowed), (stderr, _) = await gather(
                    lambda collect: collect(),
                    [
                        functools.partial(
                            _collect,
                            proc.stdout,
                            limits.output,
                            overflow=lambda: _kill(proc, group=own_group),
                        ),
                        functools.partial(_collect, proc.stderr, _STDERR_BYTES),
                    ],
                )

            returncode = await proc.wait()

    except BaseException:
        # Never leave the child running when the await is interrupted.
        # A cancelled job or any error must reclaim the process,
        # and reaping it to completion, even through a further cancel,
        # keeps it from lingering as a zombie with its pipes still open.
        _kill(proc, group=own_group)
        _ = await shielded(proc.wait())

        raise

    # The group was killed on overflow and the child is reaped, so its id may name another group by now.
    if overflowed and limits.output is not None:
        raise OutputTooLarge(limits.output)

    result = SubprocessResult(stdout=stdout, stderr=stderr, returncode=returncode)

    if returncode != 0 and returncode not in allowed_returncodes:
        raise SubprocessError(result)

    return result


def sanitized_env(*names: str) -> dict[str, str]:
    """The `PATH` and the *names* of the server's environment that are set, for a tool that must not see the rest.

    The rest of the environment holds the secrets of the server, such as the URL of its database.

    Examples:
        >>> list(sanitized_env("EXAR_UNSET_VARIABLE"))
        ['PATH']
    """
    return {
        name: value
        for name in ("PATH", *names)
        if (value := os.environ.get(name)) is not None
    }
