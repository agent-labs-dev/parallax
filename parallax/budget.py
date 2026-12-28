"""The campaign budget: admission of each trial against the campaign's spend limit, journalled across resumes."""

from __future__ import annotations

import asyncio
import fcntl
import math
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, assert_never

from pydantic import Field, TypeAdapter

from parallax.models import Model

BUDGET_POLICY = "start-gate-v1"
"""The campaign limit gates starts only. It is never handed to a running agent and never stops one."""


class BudgetRefused(RuntimeError):
    """The campaign's limit cannot hold another trial's reservation, and no trial in flight can free room."""


class _BudgetHeader(Model):
    event: Literal["header"] = "header"
    policy: str
    limit_usd: float
    reservation_usd: float


class _BudgetReserve(Model):
    event: Literal["reserve"] = "reserve"
    hold: str  # one per physical attempt
    trial: str
    amount_usd: float


class _BudgetSettle(Model):
    event: Literal["settle"] = "settle"
    hold: str
    charge_usd: float
    known: bool  # False: the trial's cost was unknown, so the charge is its full reservation


_BudgetEvent = Annotated[_BudgetHeader | _BudgetReserve | _BudgetSettle, Field(discriminator="event")]
_BUDGET_EVENT: TypeAdapter[_BudgetHeader | _BudgetReserve | _BudgetSettle] = TypeAdapter(_BudgetEvent)


@dataclass(frozen=True)
class Hold:
    """A trial's reservation, returned by `CampaignBudget.reserve` and given back to `settle`."""

    id: str
    trial: str
    amount_usd: float


class CampaignBudget:
    """Admits each trial against a campaign spend limit, across a run and every resume of it.

    Before a trial starts it reserves `reservation_usd`, an estimate of one trial's cost, and it may start only while
    everything already committed plus that hold fits the limit; otherwise it waits for a trial in flight to settle, and
    is refused when none is in flight. When the trial ends its cost replaces the hold. A cost above the hold is recorded
    as it is and stops nothing: it leaves less room for the trials after it. An unknown cost, and a trial interrupted
    before it settled, keep the full hold, so a resumed campaign never forgets money that may have been spent.

    Every step is appended to the journal (`budget.jsonl` in the run directory) and synced before it takes effect. One
    process owns a journal at a time (an exclusive lock on it); a journal written under other limits is refused.
    """

    def __init__(self, limit_usd: float, reservation_usd: float, journal: Path) -> None:
        if not all(math.isfinite(v) and v > 0 for v in (limit_usd, reservation_usd)):
            raise ValueError("a campaign budget and its per-trial reservation must be positive, finite dollars")
        self.limit, self.reservation, self.journal = limit_usd, reservation_usd, journal
        journal.parent.mkdir(parents=True, exist_ok=True)
        self._lock = journal.open("a")  # the journal is its own lock, so the run directory holds no lock file
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise ValueError(f"another process owns the campaign budget at {journal}") from None
        self.charges: dict[str, float] = {}  # hold -> what it currently commits
        self._active: set[str] = set()
        self.failed: OSError | None = None  # the journal could not be written, so no further trial may start
        self._condition = asyncio.Condition()
        try:
            self._replay()
        except BaseException:
            self._lock.close()
            raise

    @classmethod
    def from_journal(cls, journal: Path) -> CampaignBudget:
        """Reopen a budget using the immutable limit and reservation in its journal header."""
        lines = [line for line in journal.read_text().splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"the campaign budget at {journal} is empty")
        header = _BUDGET_EVENT.validate_json(lines[0])
        if not isinstance(header, _BudgetHeader):
            raise ValueError(f"the campaign budget at {journal} has no header")
        return cls(header.limit_usd, header.reservation_usd, journal)

    def _replay(self) -> None:
        header = _BudgetHeader(policy=BUDGET_POLICY, limit_usd=self.limit, reservation_usd=self.reservation)
        if not self.journal.read_text().strip():
            self._append(header)
            return
        lines = [line for line in self.journal.read_text().splitlines() if line.strip()]
        first = _BUDGET_EVENT.validate_json(lines[0])
        if first != header:
            raise ValueError(f"the campaign budget at {self.journal} was opened under {first}; resume it with the same")
        for line in lines[1:]:
            event = _BUDGET_EVENT.validate_json(line)
            match event:
                case _BudgetReserve():
                    self.charges[event.hold] = event.amount_usd
                case _BudgetSettle():
                    if event.hold not in self.charges:
                        raise ValueError(f"budget journal settles hold {event.hold}, which it never reserved")
                    self.charges[event.hold] = event.charge_usd
                case _BudgetHeader():
                    raise ValueError(f"budget journal {self.journal} holds a second header")
                case _:
                    assert_never(event)

    @property
    def committed(self) -> float:
        return math.fsum(self.charges.values())

    def _append(self, event: _BudgetHeader | _BudgetReserve | _BudgetSettle) -> None:
        descriptor = os.open(self.journal, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(descriptor, (event.model_dump_json() + "\n").encode())
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    async def reserve(self, trial: str) -> Hold:
        """Hold one trial's reservation before it starts; waits while trials in flight may free room."""
        async with self._condition:
            while not self.failed and self.committed + self.reservation > self.limit + 1e-9:
                if not self._active:
                    raise BudgetRefused(
                        f"${self.committed:.4f} of ${self.limit:.4f} is committed; "
                        f"another trial's ${self.reservation:.4f} reservation does not fit"
                    )
                await self._condition.wait()
            if self.failed:
                raise BudgetRefused(f"the spend journal could not be written: {self.failed}")
            hold = Hold(id=secrets.token_hex(8), trial=trial, amount_usd=self.reservation)
            self._append(_BudgetReserve(hold=hold.id, trial=trial, amount_usd=hold.amount_usd))
            self.charges[hold.id] = hold.amount_usd
            self._active.add(hold.id)
            return hold

    async def settle(self, hold: Hold, cost_usd: float | None) -> None:
        """Replace `hold` with the trial's cost; None (unknown) keeps the full hold. An overrun never raises."""
        if cost_usd is not None and not (math.isfinite(cost_usd) and cost_usd >= 0):
            raise ValueError(f"a trial's cost must be nonnegative, finite dollars, got {cost_usd}")
        async with self._condition:
            if hold.id not in self._active:
                raise ValueError(f"hold {hold.id} is not an open reservation")
            charge = hold.amount_usd if cost_usd is None else cost_usd
            try:
                self._append(_BudgetSettle(hold=hold.id, charge_usd=charge, known=cost_usd is not None))
            except OSError as exc:
                self.failed = exc
                self._active.remove(hold.id)  # its full charge stays committed
                self._condition.notify_all()
                raise
            self.charges[hold.id] = charge
            self._active.remove(hold.id)
            self._condition.notify_all()

    def close(self) -> None:
        self._lock.close()

    def __enter__(self) -> CampaignBudget:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
