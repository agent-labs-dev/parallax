"""Optional Inspect AI scheduler for Parallax trials."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from functools import cache
from importlib import import_module
from tempfile import TemporaryDirectory
from typing import Any


def trial(callback: Callable[[int], Awaitable[None]]) -> Any:
    async def solve(state: Any, generate: Any) -> Any:
        await callback(state.sample_id)
        return state

    return solve


@cache
def _solver() -> Any:
    return import_module("inspect_ai.solver").solver(trial)


async def schedule(keys: Sequence[str], concurrency: int, execute: Callable[[str], Awaitable[None]]) -> None:
    """Schedule one Inspect sample per trial, keeping trial data in Parallax."""
    if not keys:
        return
    inspect = import_module("inspect_ai")
    sample = import_module("inspect_ai.dataset").Sample
    failure: BaseException | None = None

    workers: set[asyncio.Future[None]] = set()

    async def dispatch(index: int) -> None:
        nonlocal failure
        if failure is not None:
            return
        # Inspect cancels at every await, including awaits in trial teardown.
        worker = asyncio.ensure_future(execute(keys[index - 1]))
        workers.add(worker)
        try:
            await asyncio.shield(worker)
        except BaseException as exc:
            if failure is None and worker.done():
                failure = exc
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise RuntimeError("Parallax trial interrupted") from None
        else:
            workers.remove(worker)

    dataset = [sample(id=i, input="trial") for i in range(1, len(keys) + 1)]
    task = inspect.Task(name="parallax", dataset=dataset, solver=_solver()(dispatch))
    with TemporaryDirectory(prefix="parallax-inspect-") as logs:
        try:
            results = await inspect.eval_async(
                task,
                model="mockllm/model",
                max_samples=concurrency,
                score=False,
                log_dir=logs,
                log_samples=False,
                log_realtime=False,
                notification=False,
                ctl_server=False,
                fail_on_error=True,
                retry_on_error=0,
            )
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
    if failure is not None:
        raise failure
    if not results:
        raise asyncio.CancelledError
    (log,) = results
    if log.status == "cancelled":
        raise asyncio.CancelledError
    if log.status != "success":
        raise RuntimeError(f"Inspect evaluation failed: {log.error.message if log.error else log.status}")
