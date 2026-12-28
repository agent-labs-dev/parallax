"""Teardown that outlives cancellation: an interrupted run still stops what it started."""

from __future__ import annotations

import asyncio
import contextlib
import signal
from collections.abc import Awaitable, Coroutine

from parallax import interrupts


async def finish_uncancelled(cleanup: Awaitable[None]) -> None:
    """Run `cleanup` to its end even when the caller is cancelled (SIGINT, a cancelled run): an
    interrupted `stop` strands the harness's remote resources. The cancel is re-raised afterwards."""
    task = asyncio.ensure_future(cleanup)
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # Ours or the cleanup's own: either way the caller's cancel must still land.
            interrupted = True
    if interrupted:
        if not task.cancelled():
            task.exception()  # retrieved, so it is not reported as never retrieved; the cancel wins
        raise asyncio.CancelledError
    task.result()


def run_to_teardown[T](main: Coroutine[None, None, T]) -> T:
    """`asyncio.run`, but every SIGINT or SIGTERM only cancels `main`. A second one (a repeated Ctrl-C, `uv run`
    forwarding its copy of the terminal's, or a CI runner's SIGTERM after its SIGINT) would otherwise raise
    KeyboardInterrupt or end the process mid-teardown and strand boxes and paid browsers. The first also starts the
    `interrupts` hooks, ahead of the unwinding, and the run ends only once they have finished."""

    async def guarded() -> T:
        hooks: asyncio.Task[None] | None = None
        task = asyncio.current_task()

        def interrupt() -> None:
            nonlocal hooks
            if hooks is None:  # created before the cancel, so the hooks see the run as it was
                hooks = asyncio.ensure_future(interrupts.interrupted())
            if task is not None:
                task.cancel()

        loop = asyncio.get_running_loop()
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, interrupt)
        try:
            return await main
        finally:
            while hooks is not None and not hooks.done():
                with contextlib.suppress(asyncio.CancelledError):  # a repeated signal must not cut the hooks short
                    await asyncio.shield(hooks)

    try:
        return asyncio.run(guarded())
    except asyncio.CancelledError:
        raise KeyboardInterrupt from None
