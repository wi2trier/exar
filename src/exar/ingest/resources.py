"""The heavy resources of a process, such as models, tokenizers, and converters, loaded once and shared by every component.

`load` calls a factory once per arguments, so components configured alike share what it loads,
and only loads of the same resource wait for each other.
The most recently used resources stay, up to a bound, and `release` drops all of them,
after which `exar.ingest.release_device_memory` returns the memory they held on the GPU.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import cast

from ..helpers import frozendict, get_name

__all__ = ["Loader", "load", "release"]


@dataclass(frozen=True, slots=True, eq=False)
class Loader:
    """A bounded cache of resources, each loaded under a lock of its own.

    Args:
        maxsize: Resources that stay, the least recently used one dropped for another.

    Examples:
        >>> loader = Loader(maxsize=1)
        >>> loader(list, "ab") is loader(list, "ab")
        True
        >>> loader(list, "cd")
        ['c', 'd']
    """

    maxsize: int = 16
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    # A lock per key ever loaded, kept since dropping one could let two loads of its key run at once.
    _locks: dict[Hashable, threading.Lock] = field(default_factory=dict, init=False)
    _resources: OrderedDict[Hashable, object] = field(
        default_factory=OrderedDict, init=False
    )

    def __call__[**P, T](
        self, factory: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """The resource *factory* returns for the arguments, called only if none is cached for them.

        Raises:
            TypeError: If an argument is unhashable.
        """
        key = (factory, args, frozendict(kwargs))

        try:
            _ = hash(key)
        except TypeError as error:
            raise TypeError(
                f"The arguments of {get_name(factory)} must be hashable to share what it loads"
            ) from error

        with self._lock:
            lock = self._locks.setdefault(key, threading.Lock())

        with lock:
            with self._lock:
                if key in self._resources:
                    self._resources.move_to_end(key)
                    return cast(T, self._resources[key])

            resource = factory(*args, **kwargs)

            with self._lock:
                self._resources[key] = resource

                if len(self._resources) > self.maxsize:
                    _ = self._resources.popitem(last=False)

        return resource

    def release(self) -> None:
        """Drops every cached resource."""
        with self._lock:
            self._resources.clear()


_LOADER = Loader()


def load[**P, T](factory: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """The resource of the process *factory* returns for the arguments, see `Loader`."""
    return _LOADER(factory, *args, **kwargs)


def release() -> None:
    """Drops every resource of the process, such as before an idle worker calls `exar.ingest.release_device_memory`."""
    _LOADER.release()
