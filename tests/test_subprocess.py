"""Unit tests for async subprocess wrappers."""

import os
from functools import partial
from pathlib import Path

import anyio
import pytest

from exar.subprocess import (
    OutputTooLarge,
    ProcessLimits,
    SubprocessError,
    require,
    sanitized_env,
)
from exar.subprocess import run as run_with_env

run = partial(run_with_env, env=sanitized_env())


class TestRun:
    """Tests for the base ``run`` function."""

    async def test_captures_stdout(self) -> None:
        result = await run(["echo", "hello"])
        assert result.stdout.strip() == b"hello"
        assert result.returncode == 0

    async def test_captures_stderr(self) -> None:
        result = await run(
            ["sh", "-c", "echo oops >&2; exit 0"],
        )
        assert "oops" in result.stderr_text

    async def test_raises_on_nonzero(self) -> None:
        with pytest.raises(SubprocessError):
            await run(["sh", "-c", "exit 42"])

    async def test_allowed_returncodes(self) -> None:
        result = await run(
            ["sh", "-c", "exit 1"],
            allowed_returncodes=(1,),
        )
        assert result.returncode == 1

    async def test_env_is_exactly_the_given_one(self) -> None:
        result = await run_with_env(
            ["sh", "-c", 'echo "$EXAR_A ${HOME-unset}"'], env={"EXAR_A": "1"}
        )
        assert result.stdout.strip() == b"1 unset"

    async def test_stdin_pipe(self) -> None:
        result = await run(["cat"], stdin=b"piped input")
        assert result.stdout == b"piped input"

    async def test_stdout_ndjson(self) -> None:
        result = await run(
            ["sh", "-c", "echo '{\"a\":1}'\necho '{\"b\":2}'"],
        )
        items = list(result.stdout_ndjson())
        assert items == [{"a": 1}, {"b": 2}]


def test_require() -> None:
    assert require("sh")

    with pytest.raises(FileNotFoundError, match="not installed"):
        require("exar-missing-binary")


class TestProcessLimits:
    """Tests for the resource caps of ``run``."""

    async def test_timeout_kills_child(self) -> None:
        with pytest.raises(TimeoutError):
            await run(["sleep", "5"], limits=ProcessLimits(timeout=0.2))

    async def test_timeout_kills_the_group_of_an_exited_child(
        self, tmp_path: Path
    ) -> None:
        # The child exits at once, while its own child holds standard output open.
        script = f"sleep 30 & echo $! > {tmp_path}/pid"

        with pytest.raises(TimeoutError):
            await run(["sh", "-c", script], limits=ProcessLimits(timeout=0.5))

        await anyio.sleep(0.2)

        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "pid").read_text()), 0)

    async def test_cpu_limit_kills_child(self) -> None:
        with pytest.raises(SubprocessError):
            await run(["sh", "-c", "while :; do :; done"], limits=ProcessLimits(cpu=1))

    async def test_output_limit_kills_child(self) -> None:
        with pytest.raises(OutputTooLarge, match="exceeds 1000 bytes"):
            await run(["yes"], limits=ProcessLimits(output=1000))

    async def test_file_size_limit_stops_writes(self, tmp_path: Path) -> None:
        big = tmp_path / "big"

        with pytest.raises(SubprocessError):
            await run(
                ["sh", "-c", f"head -c 1000000 /dev/zero > {big}"],
                limits=ProcessLimits(files=4096),
            )

        # The bash 3.2 of macOS reads the POSIX blocks of 512 bytes as KiB.
        assert big.stat().st_size <= 2 * 4096
