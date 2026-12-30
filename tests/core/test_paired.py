"""Comparisons read from real eval logs, written by a scripted agent and a scripted scorer."""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from inspect_ai import eval as run_eval
from inspect_ai.agent import agent
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import Score, accuracy, scorer
from parallax.paired import compare, render, side
from parallax.scenario import NOW, evaluation
from parallax.task import load_task

TASKS = Path(__file__).parent / "fixtures" / "tasks"
MAIL, STEPS = "mini-mail", "mini-steps"


@asynccontextmanager
async def idle(trial):
    @agent
    def control():
        async def execute(state, turn):
            return state

        return execute

    yield control()


@asynccontextmanager
async def asking(trial):
    @agent
    def control():
        async def execute(state, turn):
            state.output = await get_model().generate("hello")
            return state

        return execute

    yield control()


@scorer(metrics=[accuracy()])
def scripted(verdicts: dict, judge: str):
    async def score(state, target) -> Score:
        value = verdicts.get((state.sample_id, state.epoch), 1)
        if value is None:
            return Score.unscored(reason="invalid")
        return Score(value=value, metadata={"judge_identity": judge})

    return score


def run(log_dir: Path, name: str, verdicts=None, *, judge="panel", repeats=2, tasks=(MAIL, STEPS), now=None, **kw):
    loaded = [load_task(TASKS / t, now) for t in tasks]
    eval_ = evaluation(loaded, idle, scripted(verdicts or {}, judge), name=name, repeats=repeats, **kw)
    return run_eval(eval_, model="mockllm/model", log_dir=str(log_dir), display="none")[0].location


def test_a_complete_comparison_weighs_each_task_the_same(tmp_path):
    run(tmp_path, "a", {(STEPS, 1): 0})
    run(tmp_path, "b", {(MAIL, 1): 0, (MAIL, 2): 0})
    result = compare(side(tmp_path, "a"), side(tmp_path, "b"))
    assert (len(result.paired), result.planned, result.delta) == (4, 4, 0.25)
    assert result.interval == (-0.5, 1.0)
    assert "a minus b: +25.0 points" in render(result)


def test_missing_run_dates_are_reported_without_claiming_a_mismatch(tmp_path):
    run(tmp_path, "a")
    a, b = side(tmp_path, "a"), side(tmp_path, "a")
    a.trials[MAIL, 1].attempts[-1].store.pop(NOW)
    for product in (a, b):
        product.trials[MAIL, 2].attempts[-1].store.pop(NOW)
    text = render(compare(a, b))
    assert "Run dates are missing for 2 of those pairs" in text
    assert "different days" not in text
    assert "4 of 4 planned trials" in text


def test_pairs_that_ran_on_different_days_are_counted(tmp_path, monkeypatch):
    for name, at in (("a", datetime(2026, 5, 31, 23, 59, tzinfo=UTC)), ("b", datetime(2026, 6, 1, 0, 1, tzinfo=UTC))):
        clock = type("Clock", (datetime,), {"now": classmethod(lambda cls, tz=None, at=at: at)})
        monkeypatch.setattr("parallax.scenario.datetime", clock)
        run(tmp_path, name)
    a, b = side(tmp_path, "a"), side(tmp_path, "b")
    assert "4 of those pairs ran on different days" in render(compare(a, b))
    assert "different days" not in render(compare(a, a))


@pytest.mark.parametrize("both", [False, True])
def test_a_trial_without_a_verdict_withholds_the_difference_even_when_both_sides_lack_it(tmp_path, both):
    run(tmp_path, "a", {(MAIL, 1): None})
    run(tmp_path, "b", {(MAIL, 1): None} if both else {})
    result = compare(side(tmp_path, "a"), side(tmp_path, "b"))
    assert (len(result.paired), result.planned, result.delta, result.interval) == (3, 4, None, None)
    assert "No difference is given" in render(result)


def test_a_planned_trial_that_was_never_logged_still_counts(tmp_path):
    for name in ("a", "b"):
        log = read_eval_log(run(tmp_path, name))
        log.samples = [s for s in log.samples if (s.id, s.epoch) != (STEPS, 2)]
        write_eval_log(log, log.location)
    result = compare(side(tmp_path, "a"), side(tmp_path, "b"))
    assert (len(result.paired), result.planned, result.delta) == (3, 4, None)
    assert f"| {STEPS} #2 | missing | missing |" in render(result)


def test_sides_planned_or_judged_differently_are_refused(tmp_path):
    run(tmp_path, "a")
    run(tmp_path, "more", repeats=3)
    run(tmp_path, "fewer", tasks=(MAIL,))
    run(tmp_path, "other-judge", judge="another panel")
    for name in ("more", "fewer"):
        with pytest.raises(ValueError, match="not planned on the same"):
            compare(side(tmp_path, "a"), side(tmp_path, name))
    with pytest.raises(ValueError, match="different judges"):
        compare(side(tmp_path, "a"), side(tmp_path, "other-judge"))


def test_a_side_graded_partly_by_another_judge_is_refused(tmp_path):
    log = read_eval_log(run(tmp_path, "a"))
    log.samples[0].scores["scripted"].metadata["judge_identity"] = "another panel"
    write_eval_log(log, log.location)
    with pytest.raises(ValueError, match="2 judge identities"):
        side(tmp_path, "a")


def test_a_task_changed_on_one_side_is_refused(tmp_path):
    changed = tmp_path / "tasks" / MAIL
    shutil.copytree(TASKS / MAIL, changed)
    (changed / "instruction.md").write_text("Do something else.\n")
    run(tmp_path / "logs", "a", tasks=(MAIL,))
    run(tmp_path / "logs", "b", tasks=(changed,))
    with pytest.raises(ValueError, match="not planned on the same"):
        compare(side(tmp_path / "logs", "a"), side(tmp_path / "logs", "b"))


def test_sides_given_different_time_limits_are_not_compared(tmp_path):
    run(tmp_path, "a", deadline_s=60)
    run(tmp_path, "b", deadline_s=600)
    with pytest.raises(ValueError, match="different time limits"):
        compare(side(tmp_path, "a"), side(tmp_path, "b"))


def test_one_task_gives_a_difference_and_no_interval(tmp_path):
    run(tmp_path, "a", tasks=(MAIL,))
    run(tmp_path, "b", {(MAIL, 1): 0}, tasks=(MAIL,))
    result = compare(side(tmp_path, "a"), side(tmp_path, "b"))
    assert (result.delta, result.interval) == (0.5, None)
    assert "+50.0 points (no interval from one task)" in render(result)


@pytest.mark.parametrize("other", ["vendor/model", "vendor/fallback"])
def test_one_model_is_claimed_only_when_the_replies_show_it_served_both(tmp_path, other):
    for name, served in (("a", "vendor/model"), ("b", other)):
        model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content(served, "hi")] * 2, memoize=False)
        planned = evaluation([load_task(TASKS / MAIL)], asking, scripted({}, "panel"), name=name, repeats=2)
        run_eval(planned, model=model, log_dir=str(tmp_path), display="none")
    text = render(compare(side(tmp_path, "a"), side(tmp_path, "b")))
    assert f"b was served by {other} (host not named 2)." in text
    assert ("do not show that it alone served both" in text) == (other != "vendor/model")
