import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from exar.ingest.resources import Loader


def test_one_resource_per_key() -> None:
    loader = Loader()
    first = loader(list, "ab")

    assert loader(list, "ab") is first
    assert loader(list, "cd") is not first

    with pytest.raises(TypeError, match="hashable"):
        _ = loader(tuple, [1])


def test_concurrent_loads_of_a_key_call_the_factory_once() -> None:
    loader = Loader()
    calls: list[str] = []
    barrier = threading.Barrier(4)

    def factory(name: str) -> object:
        calls.append(name)
        return object()

    def get(_: int) -> object:
        _ = barrier.wait(timeout=5)
        return loader(factory, "model")

    with ThreadPoolExecutor(4) as pool:
        loaded = set(map(id, pool.map(get, range(4))))

    assert calls == ["model"]
    assert len(loaded) == 1


def test_loads_of_different_keys_do_not_wait_for_each_other() -> None:
    loader = Loader()
    started, other = threading.Event(), threading.Event()

    def slow(name: str) -> str:
        started.set()
        assert other.wait(timeout=5)
        return name

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(loader, slow, "a")
        assert started.wait(timeout=5)
        assert loader(str, "b") == "b"
        other.set()

        assert future.result() == "a"


def test_bounded_and_released() -> None:
    loader = Loader(maxsize=2)
    a, b = loader(list, "a"), loader(list, "b")
    assert loader(list, "a") is a
    _ = loader(list, "c")

    assert loader(list, "a") is a
    assert loader(list, "b") is not b

    loader.release()

    assert loader(list, "a") is not a


def test_a_load_that_a_release_overtook_is_not_kept() -> None:
    loader = Loader()
    started, finished = threading.Event(), threading.Event()
    calls: list[str] = []

    def blocking(name: str) -> object:
        calls.append(name)
        started.set()
        assert finished.wait(timeout=5)

        return object()

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(loader, blocking, "a")
        assert started.wait(timeout=5)

        loader.release()
        finished.set()
        first = future.result()

    assert loader(blocking, "a") is not first
    assert calls == ["a", "a"]
