"""The state of one run of a capability, derived when the run starts and read by its hooks.

pydantic-ai shares a capability across runs, so a capability whose hooks need what its run computed
returns a copy made for the run from `for_run`.
`PerRun` is that pattern once: a subclass computes the state of the run in `begin`,
and its hooks read it as `run`, so no capability mutates itself or keeps a second copy of its fields.
What pydantic-ai asks of a capability before any run, such as its instructions when an agent is built, sees `state` as `None`.
A subclass of `AbstractCapability` is a plain dataclass, since pydantic-ai's base is not frozen.
"""

from abc import ABC, abstractmethod
from copy import replace
from dataclasses import dataclass, field
from typing import override

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability

__all__ = ["PerRun"]


@dataclass(kw_only=True)
class PerRun[D, S](AbstractCapability[D], ABC):
    """A capability whose hooks read the state `begin` computed when their run started.

    Args:
        state: The state of the run, set by `for_run` on the copy that serves it, never by hand.

    Examples:
        >>> import asyncio
        >>> from pydantic_ai import Agent
        >>> from pydantic_ai.models.test import TestModel
        >>> @dataclass(kw_only=True)
        ... class Greeting(PerRun[None, str]):
        ...     async def begin(self, ctx: RunContext[None]) -> str:
        ...         return "Hello."
        ...
        ...     def get_instructions(self) -> str:
        ...         return self.state or ""
        >>> asyncio.run(Agent(TestModel(), capabilities=[Greeting()]).run("Hi")).all_messages()[0].instructions
        'Hello.'
    """

    state: S | None = field(default=None, repr=False, compare=False)

    @abstractmethod
    async def begin(self, ctx: RunContext[D]) -> S:
        """The state of the run that starts with the context, which may depend on its deps and prompt."""

    @override
    async def for_run(self, ctx: RunContext[D]) -> PerRun[D, S]:
        """A copy of the capability that serves this run with its state."""
        return replace(self, state=await self.begin(ctx))

    @property
    def run(self) -> S:
        """The state of the run this capability serves.

        Raises:
            RuntimeError: If it was not made for a run by `for_run`.
        """
        if self.state is None:
            raise RuntimeError(f"{type(self).__name__} was not made for a run")

        return self.state
