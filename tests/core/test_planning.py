"""The static trial matrix is the same in `--dry-run` and in the run, and neither boots anything to fail on it."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from parallax import cli, runner
from parallax.harnesses import base as registry
from parallax.harnesses.base import load_harness
from parallax.models import CostSource, HarnessInfo, HarnessKind, Isolation, Task, XFail
from parallax.planning import TrialPlan
from parallax.runner import RunOptions, run_async
from parallax.task import discover
from parallax.track import sink

TASKS = Path(__file__).parent / "fixtures" / "tasks"
AGENT = HarnessInfo(
    name="agent", kind=HarnessKind.PRODUCT, capabilities=frozenset(), pins_model=True,
    cost_source=CostSource.NONE, isolation=Isolation.HOST,
)  # fmt: skip
PAIRS = (("mini-mail", "m/y"), ("mini-repo", "m/x"))


class Agent:
    info = AGENT

    async def version(self, box: object) -> str:
        return "1"


def fake_load(name: str) -> object:
    return Agent() if name == "agent" else load_harness(name)


def fixtures() -> list[Task]:
    """The fixture tasks, `mini-steps` marked xfail."""
    xfail = XFail(reason="known", issue="https://example.com/1")
    return [
        t.model_copy(update={"meta": t.meta.model_copy(update={"xfail": xfail})}) if t.id == "mini-steps" else t
        for t in discover([TASKS])
    ]


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "load_harness", fake_load)
    monkeypatch.setattr(registry, "load_harness", fake_load)
    monkeypatch.setattr(cli, "tasks_for", lambda select, roots: fixtures())


def no_boot(monkeypatch: pytest.MonkeyPatch) -> None:
    def booted(*args: object, **kwargs: object) -> None:
        pytest.fail("booted infrastructure")

    for owner, name in ((runner, "services"), (runner, "open_box"), (runner, "CampaignBudget"), (sink, "connect")):
        monkeypatch.setattr(owner, name, booted)


def dry_run(harnesses: str, *extra: str) -> int:
    argv = ["run", "--harness", harnesses, "--model", "m/x,m/y", "--repeats", "2", "--isolation", "host", "--dry-run"]
    return cli.main([*argv, "--budget", "1", "--reserve", "1", *extra])


async def test_dry_run_lists_the_keys_the_run_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    planned: list[tuple[str, str, str | None, int]] = []

    async def capture(session: object, todo: Sequence[TrialPlan], *args: object, **kwargs: object) -> list[object]:
        planned.extend(p.identity for p in todo)
        return []

    monkeypatch.setattr(runner, "execute_all", capture)
    monkeypatch.setattr(runner, "start_order", list)  # plan order, not admission order
    opts = RunOptions(out=tmp_path / "run", isolation=Isolation.HOST, repeats=2, pairs=PAIRS, retry_invalid=0)
    await run_async(fixtures(), ["agent", "oracle"], ["m/x", "m/y"], opts)

    with monkeypatch.context() as patch:
        no_boot(patch)
        assert dry_run("agent,oracle", *(f"--pair={t}={m}" for t, m in PAIRS)) == cli.OK
    *lines, total = capsys.readouterr().out.splitlines()

    # The control runs no model, so no `TASK=MODEL` pair names it; xfail `mini-steps` is left out of both.
    assert planned == [(t, "agent", m, r) for t, m in (("mini-repo", "m/x"), ("mini-mail", "m/y")) for r in (0, 1)]
    # The capability-less agent's trials are planned too, then recorded NA.
    assert [line.split(" NA: ")[0] for line in lines] == [f"{t} {h} {m} #{r}" for t, h, m, r in planned]
    assert total.startswith("4 trials (4 NA) -> ")


def test_dry_run_gives_a_model_free_control_one_trial_per_task_and_repeat(capsys: pytest.CaptureFixture[str]) -> None:
    assert dry_run("oracle") == cli.OK
    *lines, _ = capsys.readouterr().out.splitlines()
    assert lines == [f"{t} oracle - #{r}" for t in ("mini-mail", "mini-repo") for r in (0, 1)]


def test_dry_run_says_why_a_trial_is_not_applicable(capsys: pytest.CaptureFixture[str]) -> None:
    assert dry_run("agent", "--include-xfail") == cli.OK
    *lines, total = capsys.readouterr().out.splitlines()
    assert "mini-repo agent m/x #0 NA: requires mcp, shell, workspace" in lines
    assert total.startswith("12 trials (12 NA) -> ")


@pytest.mark.parametrize(
    ("harnesses", "pair", "code"),
    [("agent", "mini-repo=m/z", cli.USAGE), ("oracle", "mini-repo=m/x", cli.USAGE), ("nope", "a=b", cli.ENVIRONMENT)],
)
def test_dry_run_fails_on_an_unknown_pair_or_harness(
    monkeypatch: pytest.MonkeyPatch, harnesses: str, pair: str, code: int
) -> None:
    no_boot(monkeypatch)
    assert dry_run(harnesses, "--pair", pair) == code


async def test_a_run_refuses_an_unknown_pair_before_it_boots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_boot(monkeypatch)
    opts = RunOptions(out=tmp_path / "run", isolation=Isolation.HOST, pairs=(("mini-repo", "m/z"),))
    with pytest.raises(ValueError, match="mini-repo=m/z"):
        await run_async(fixtures(), ["agent"], ["m/x"], opts)
    assert not (tmp_path / "run").exists()


def test_preview_rejects_an_incomplete_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    no_boot(monkeypatch)
    assert cli.main(["run", "--harness", "oracle", "--dry-run", "--budget", "1"]) == cli.USAGE
