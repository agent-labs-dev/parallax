"""A product is told how long its trial has left, so it can end a turn itself and keep what it had said."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from inspect_ai import eval as run_eval
from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ModelOutput
from parallax.scenario import evaluation
from parallax.scoring import judged
from parallax.task import load_task

TASK = load_task(Path(__file__).parent / "fixtures" / "tasks" / "mini-mail")


def test_a_product_sees_the_time_its_trial_has_left(tmp_path: Path) -> None:
    seen: list[float | None] = []

    @asynccontextmanager
    async def product(trial):
        @agent(name="product")
        def clocked() -> Agent:
            async def execute(state: AgentState, turn) -> AgentState:
                seen.append(trial.remaining_s)
                state.output = ModelOutput.from_content("none", "done")
                return state

            return execute

        yield clocked()

    for deadline in (60, None):
        eval_ = evaluation([TASK], product, judged(), deadline_s=deadline)
        [log] = run_eval(eval_, model="mockllm/model", log_dir=str(tmp_path), display="none", score=False)
        assert log.status == "success"
    limited, unlimited = seen
    assert limited is not None and 0 < limited <= 60 and unlimited is None
