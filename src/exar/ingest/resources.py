"""The heavy resources of a process, such as models, tokenizers, and converters, loaded once and shared by every component.

`load` calls a factory once per arguments, so components configured alike share what it loads,
and only loads of the same resource wait for each other.
The most recently used resources stay, up to a bound, and `release` drops all of them,
after which `exar.ingest.executors.release_device_memory` returns the memory they held on the GPU.
"""

from collections.abc import Callable

from .._shared.loader import Loader

__all__ = ["SHARED", "Loader", "load", "release"]

SHARED = Loader()
"""The cache of the process, which `load` and `release` use."""


def load[**P, T](factory: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """The resource of the process *factory* returns for the arguments, see `Loader`."""
    return SHARED(factory, *args, **kwargs)


def release() -> None:
    """Drops every resource of the process, such as before an idle worker calls `exar.ingest.executors.release_device_memory`."""
    SHARED.release()
