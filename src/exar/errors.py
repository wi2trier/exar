"""Errors of exar, distinguishing refused requests and conflicting writes from failed agents.

Hosts report `Refused` and `Conflict` to the client, since a request caused them,
and every other exception as a failure.
A tool raises `Retry` for input the model can fix, which framework integrations hand back to the model.
`exar.cbrkit` translates the errors of cbrkit into these, so hosts catch one hierarchy.
"""

from collections.abc import Sequence

from ._shared.errors import Conflict, Error, MissingExtra, Refused, Unbound

__all__ = [
    "AgentError",
    "Conflict",
    "Error",
    "MissingExtra",
    "ProcessError",
    "Refused",
    "Retry",
    "Unbound",
    "UnknownName",
]


class Retry(Exception):
    """A tool failure the model can fix by calling the tool again with other input.

    Framework integrations translate it into their own retry signal,
    such as `ModelRetry` in pydantic-ai or a tool error over MCP, see `exar.tools.translate_retry`.
    """


class ProcessError(ValueError):
    """A BPMN process has problems that keep it from running, see `exar.bpmn.validate`.

    Args:
        problems: A description of every problem.
    """

    def __init__(self, problems: Sequence[str], /) -> None:
        super().__init__("Invalid process:\n" + "\n".join(problems))
        self.problems = list(problems)


class UnknownName(ValueError):
    """A name of an agent, experience, or workflow that nothing of the host or the spec answers to, so far."""

    def __init__(self, message: str, names: Sequence[str]) -> None:
        super().__init__(message)
        self.names = names


class AgentError(Exception):
    """An agent failed or was stopped before it produced a result."""
