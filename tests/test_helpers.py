import threading
from concurrent.futures import ThreadPoolExecutor

from exar.helpers import run_in_executor, run_sync
from exar.ingest import Offloaded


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
