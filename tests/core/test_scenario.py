"""Tasks run by Inspect AI itself: world writes, turns, scheduled fires and faults, with the runner unimportable."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
FIXTURES = ROOT / "tests" / "core" / "fixtures" / "tasks"

pytestmark = pytest.mark.docker


@pytest.fixture(autouse=True)
def _docker() -> None:
    if subprocess.run(["docker", "info"], capture_output=True).returncode:
        pytest.skip("no docker daemon")


def native(task: Path, out: Path, fault: str = "") -> dict:
    done = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "core" / "native_scenario.py"), str(task), str(out), fault],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout[done.stdout.index("{\n") :])
    assert report["left_behind"] == [] and report["old_engine_loaded"] == []
    return report


@pytest.mark.parametrize(
    ("task", "calls"),
    [
        (FIXTURES / "mini-mail", [(1, 1, "mail_send")]),
        (
            FIXTURES / "mini-steps",
            [(1, 1, "mail_create_draft"), (2, 1, "mail_update_draft"), (2, 1, "mail_send_draft")],
        ),
        (
            ROOT / "tasks" / "core" / "schedule-event-driven-watch",
            [(1, 1, "scheduler_create_job"), (2, 2, "mail_search")],
        ),
    ],
    ids=["write", "two-turns", "scheduled-fire"],
)
def test_a_saved_log_holds_the_world_receipt_and_rescores_the_same(tmp_path: Path, task: Path, calls: list) -> None:
    report = native(task, tmp_path)
    assert report["status"] == "success" and report["sample_errors"] == []
    assert report["scores"] == report["rescored"] == ["1", "1"]
    assert [(c["turn"], c["session"], c["tool"]) for c in report["receipt"]["calls"]] == calls


def test_a_product_that_dies_mid_turn_is_unscored_never_failed(tmp_path: Path) -> None:
    report = native(FIXTURES / "mini-mail", tmp_path, "turn")
    # Each repeat reached its own fault, so neither was cancelled by the other, and the log stays retryable.
    assert report["sample_errors"] == ["RuntimeError('injected: product died mid-turn')"] * 2
    assert report["status"] == "error"
    assert report["scores"] == [] and report["rescored"] == ["nan", "nan"]
