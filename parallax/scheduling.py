"""Schedule opaque attempt keys. Only the campaign can open or record a trial."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence

type Execute = Callable[[str], Awaitable[None]]
type Schedule = Callable[[Sequence[str], int, Execute], Awaitable[None]]


async def local(keys: Sequence[str], concurrency: int, execute: Execute) -> None:
    """Keep only active workers in memory. Drain siblings before services close."""
    queue = iter(keys)

    stopped = False

    async def worker() -> None:
        nonlocal stopped
        try:
            for key in queue:
                if stopped:
                    return
                await execute(key)
        except BaseException:
            stopped = True
            raise

    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(keys)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


async def dispatch(keys: Sequence[str], concurrency: int, execute: Execute, schedule: Schedule) -> None:
    """An engine must deliver every key once and await all callbacks before returning."""
    if not keys:
        return
    pending = set(keys)
    if len(pending) != len(keys):
        raise ValueError("duplicate planned trial key")
    active: set[asyncio.Task[object]] = set()
    completed = 0
    closed = False

    async def checked(key: str) -> None:
        nonlocal completed
        if closed or key not in pending:
            raise ValueError("unexpected or duplicate scheduled trial")
        if len(active) >= concurrency:
            raise ValueError("scheduler exceeded the concurrency limit")
        task = asyncio.current_task()
        assert task is not None
        pending.remove(key)
        active.add(task)
        try:
            await execute(key)
            completed += 1
        finally:
            active.remove(task)

    try:
        await schedule(keys, concurrency, checked)
        if completed != len(keys):
            raise ValueError("scheduler left unfinished trials")
    finally:
        closed = True
        if active:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
