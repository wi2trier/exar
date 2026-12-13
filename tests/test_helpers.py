import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar

from exar.helpers import gather, run_in_executor, run_sync
from exar.ingest.host import Offloaded


async def test_bounded_gather_isolates_each_call_from_the_iterator() -> None:
    marker = ContextVar("marker", default="caller")

    def items() -> Iterator[int]:
        with marker.set("iterator"):
            yield from range(2)

    async def read_then_set(item: int) -> str:
        previous = marker.get()
        marker.set(str(item))

        return previous

    assert await gather(read_then_set, items(), limit=1) == ["iterator", "iterator"]
    assert marker.get() == "caller"


async def test_offloaded_threads_await_on_the_loop_of_their_caller() -> None:
    async def loop() -> threading.Thread:
        return threading.current_thread()

    def current(_: object) -> threading.Thread:
        return run_sync(loop())

    threads = [
        await Offloaded(current)(None),
        await run_in_executor(None, current, None),
    ]

    assert threads == [threading.current_thread()] * 2


async def test_run_in_executor_runs_in_the_executor() -> None:
    with ThreadPoolExecutor(1, thread_name_prefix="pool") as pool:
        name = await run_in_executor(pool, lambda: threading.current_thread().name)

    assert name.startswith("pool")
