"""What the wrappers of command line tools share, a failure worded for the model."""

from collections.abc import Generator
from contextlib import contextmanager

from ...errors import Retry
from ...subprocess import OutputTooLarge, SubprocessError
from ...text import os_reason

__all__ = ["failing_as_command"]


def _failure(binary: str, error: SubprocessError | TimeoutError | OSError, /) -> str:
    """Why a run of a binary failed, as the model reads it.

    Examples:
        >>> _failure("jq", TimeoutError())
        'jq failed: timed out'
    """
    match error:
        case SubprocessError():
            return f"{binary} failed: {error.result.stderr_text.strip()}"

        case TimeoutError():
            return f"{binary} failed: timed out"

        case OSError():
            return f"{binary} failed: {os_reason(error)}"


@contextmanager
def failing_as_command(binary: str, narrow: str, /, *arguments: str) -> Generator[None]:
    """Turns the failure of a run of *binary* into a `Retry` the model can read, whose output over the limit advises to *narrow*.

    The *arguments* the model wrote, such as a filter or a pattern, are refused first if they hold a NUL character,
    which no command line can pass.

    Raises:
        Retry: If an argument holds a NUL character, or the run fails, times out, cannot start, or writes too much.
    """
    if any("\0" in argument for argument in arguments):
        raise Retry(
            f"{binary} failed: an argument holds a NUL character, which a command line cannot pass"
        )

    try:
        yield
    except OutputTooLarge as error:
        raise Retry(f"{binary} failed: {error}, {narrow}") from error
    except (SubprocessError, TimeoutError, OSError) as error:
        raise Retry(_failure(binary, error)) from error
