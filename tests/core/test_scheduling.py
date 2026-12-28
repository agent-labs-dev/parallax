import asyncio
from collections.abc import Sequence

import pytest
from parallax.scheduling import Execute, dispatch, local


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_worker_failure_drains_other_trials_before_teardown(failure: type[BaseException]) -> None:
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def trial(key: str) -> None:
        if key == "fail":
            await started.wait()
            raise failure("failed trial")
        assert key == "busy"
        try:
            started.set()
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    with pytest.raises(failure):
        await dispatch(("fail", "busy", "queued"), 2, trial, local)
    assert cleaned.is_set()


@pytest.mark.parametrize("received", [("a",), ("a", "a"), ("unknown",)])
async def test_scheduler_cannot_skip_repeat_or_invent_trials(received: tuple[str, ...]) -> None:
    executed = []

    async def trial(key: str) -> None:
        executed.append(key)

    async def broken(keys: Sequence[str], concurrency: int, execute: Execute) -> None:
        for key in received:
            await execute(key)

    with pytest.raises(ValueError):
        await dispatch(("a", "b"), 1, trial, broken)
    assert executed == ([] if received == ("unknown",) else ["a"])


async def test_scheduler_cannot_leave_unowned_work() -> None:
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def trial(key: str) -> None:
        assert key == "a"
        try:
            started.set()
            await asyncio.Future()
        finally:
            cleaned.set()

    async def broken(keys: Sequence[str], concurrency: int, execute: Execute) -> None:
        worker = asyncio.ensure_future(execute("a"))
        await started.wait()
        assert not worker.done()
        await execute("b")

    with pytest.raises(ValueError, match="concurrency"):
        await dispatch(("a", "b"), 1, trial, broken)
    assert cleaned.is_set()


async def test_inspect_schedules_only_opaque_keys() -> None:
    pytest.importorskip("inspect_ai")
    from parallax.inspect_ai import schedule

    completed = []

    async def trial(key: str) -> None:
        completed.append(key)

    await dispatch(("first", "second"), 2, trial, schedule)
    await dispatch(("retry",), 1, trial, schedule)
    assert sorted(completed) == ["first", "retry", "second"]


@pytest.mark.parametrize("failure", [LookupError, asyncio.CancelledError])
async def test_inspect_propagates_worker_failure(failure: type[BaseException]) -> None:
    pytest.importorskip("inspect_ai")
    from parallax.inspect_ai import schedule

    async def trial(key: str) -> None:
        raise failure

    with pytest.raises(failure):
        await dispatch(("first",), 1, trial, schedule)
