from __future__ import annotations

import asyncio
import json

import pytest
from parallax.budget import BudgetRefused, CampaignBudget


async def test_the_budget_admits_trials_while_their_reservations_fit_and_settles_their_cost(tmp_path) -> None:
    journal = tmp_path / "budget.jsonl"
    with CampaignBudget(1.0, 0.4, journal) as budget:
        first = await budget.reserve("a")
        second = await budget.reserve("b")
        assert budget.committed == pytest.approx(0.8)
        await budget.settle(first, 0.1)  # the cost replaces the hold, freeing room
        third = await budget.reserve("c")
        await budget.settle(second, None)  # unknown: the full hold stays committed
        await budget.settle(third, 0.5)  # an overrun is recorded as it is and stops nothing
        assert budget.committed == pytest.approx(1.0)
        with pytest.raises(BudgetRefused, match="does not fit"):
            await budget.reserve("d")
    events = [json.loads(line)["event"] for line in journal.read_text().splitlines()]
    assert events == ["header", "reserve", "reserve", "settle", "reserve", "settle", "settle"]


async def test_a_resumed_budget_keeps_an_interrupted_hold_and_refuses_other_limits(tmp_path) -> None:
    journal = tmp_path / "budget.jsonl"
    with CampaignBudget(1.0, 0.6, journal) as budget:
        await budget.reserve("interrupted")  # never settled: the process died inside the trial
    with CampaignBudget(1.0, 0.6, journal) as resumed:
        assert resumed.committed == pytest.approx(0.6)
        with pytest.raises(BudgetRefused):
            await resumed.reserve("next")
    with pytest.raises(ValueError, match="same"):
        CampaignBudget(2.0, 0.6, journal)


async def test_a_reservation_waits_for_a_trial_in_flight_to_settle(tmp_path) -> None:
    with CampaignBudget(1.0, 0.6, tmp_path / "budget.jsonl") as budget:
        running = await budget.reserve("a")
        waiting = asyncio.create_task(budget.reserve("b"))
        await asyncio.sleep(0)
        assert not waiting.done()
        await budget.settle(running, 0.2)
        assert (await waiting).trial == "b"


def test_one_process_owns_a_budget_journal(tmp_path) -> None:
    with CampaignBudget(1.0, 0.5, tmp_path / "budget.jsonl"), pytest.raises(ValueError, match="another process"):
        CampaignBudget(1.0, 0.5, tmp_path / "budget.jsonl")


async def test_a_journal_that_cannot_be_written_refuses_waiting_trials(tmp_path, monkeypatch) -> None:
    with CampaignBudget(1, 1, tmp_path / "budget.jsonl") as budget:
        hold = await budget.reserve("a")
        waiting = asyncio.create_task(budget.reserve("b"))
        await asyncio.sleep(0)

        def full(_event):
            raise OSError("no space left")

        monkeypatch.setattr(budget, "_append", full)
        with pytest.raises(OSError, match="no space"):
            await budget.settle(hold, 0.1)
        with pytest.raises(BudgetRefused, match="could not be written"):
            await asyncio.wait_for(waiting, 5)
        assert budget.committed == 1
