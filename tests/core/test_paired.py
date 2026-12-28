import pytest
from parallax.models import Verdict
from parallax.paired import Outcome, Pair, TrialKey, compare

A = TrialKey("a", "hash-a", 0)
B = TrialKey("b", "hash-b", 0)
PASS = Outcome(A, Verdict.PASS, "policy")
FAIL = Outcome(A, Verdict.FAIL, "policy")


def test_task_clustered_delta_joins_by_key() -> None:
    a1, b1 = TrialKey("a", "hash-a", 1), TrialKey("b", "hash-b", 1)
    plan = [A, a1, B, b1]
    left = [Outcome(k, Verdict.FAIL if k == b1 else Verdict.PASS, "policy") for k in plan]
    right = [Outcome(k, Verdict.PASS if k.task_id == "b" else Verdict.FAIL, "policy") for k in reversed(plan)]
    result = compare(plan, left, right, judge_identity="policy")
    assert result.paired == 4
    assert result.pairs[1] == Pair(a1, Verdict.PASS, Verdict.FAIL)
    assert result.delta == 0.25
    assert result.interval == (-0.5, 1.0)


@pytest.mark.parametrize("verdict", [None, Verdict.NA, Verdict.INVALID, Verdict.UNGRADED])
def test_incomplete_plan_retains_reasons_and_withholds_delta(verdict: Verdict | None) -> None:
    left = [PASS] if verdict is None else [PASS, Outcome(B, verdict, "policy")]
    right = [FAIL] if verdict is None else [FAIL, Outcome(B, Verdict.PASS, "policy")]
    result = compare([A, B], left, right, judge_identity="policy")
    assert result.pairs == (
        Pair(A, Verdict.PASS, Verdict.FAIL),
        Pair(B, verdict, None if verdict is None else Verdict.PASS),
    )
    assert result.paired == 1
    assert result.delta is result.interval is None


def test_disjoint_repeats_are_never_paired() -> None:
    a1 = TrialKey("a", "hash-a", 1)
    result = compare([A, a1], [PASS], [Outcome(a1, Verdict.FAIL, "policy")], judge_identity="policy")
    assert result.paired == 0
    assert result.delta is None


def test_refuse_ambiguous_or_changed_evidence() -> None:
    changed = TrialKey("a", "changed", 1)
    with pytest.raises(ValueError, match="conflicting task hashes"):
        compare([A, changed], [], [], judge_identity="policy")
    with pytest.raises(ValueError, match="outside plan"):
        compare([A], [Outcome(TrialKey("a", "changed", 0), Verdict.PASS, "policy")], [FAIL], judge_identity="policy")
    with pytest.raises(ValueError, match="duplicate planned"):
        compare([A, A], [PASS], [FAIL], judge_identity="policy")
    with pytest.raises(ValueError, match="duplicate right"):
        compare([A], [PASS], [FAIL, PASS], judge_identity="policy")
    with pytest.raises(ValueError, match="judge identity mismatch"):
        compare([A], [PASS], [Outcome(A, Verdict.FAIL, "other")], judge_identity="policy")


def test_evaluation_modules_load_without_campaign_execution() -> None:
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
import parallax.paired
assert 'langfuse' not in sys.modules
import parallax.regrade
import parallax.controls
assert 'parallax.runner' not in sys.modules
assert 'inspect_ai' not in sys.modules
""",
        ],
        check=True,
    )
