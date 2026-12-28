"""Compare two products from one local or verified tracked run."""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from parallax.models import Verdict
from parallax.paired import Outcome, TrialKey, compare
from parallax.track.compare import VERIFIED, RunRecord
from parallax.track.projection import ItemInput, ItemOutput, planned_task_sha256, project
from parallax.track.rows import load_run


def product(runs: Sequence[RunRecord], name: str) -> RunRecord:
    matches = [r for r in runs if r.metadata.get("harness") == name or r.row == name]
    if len(matches) != 1:
        raise ValueError(f"expected one experiment for {name}, found {len(matches)}")
    return matches[0]


def local_report(path: Path, left: str, right: str) -> str:
    """Use the selected local attempts without claiming upload verification."""
    try:
        loaded = load_run(path)
    except OSError as exc:
        raise ValueError(f"cannot read local run: {exc}") from exc
    projected = project(loaded)
    runs = []
    traces = {}
    for spec in projected.runs:
        meta = {k: v if isinstance(v, str) else json.dumps(v) for k, v in spec.metadata.items()}
        runs.append(RunRecord(spec.name, spec.row, projected.created_at, meta, {}, {}))
        traces[spec.row] = spec.traces

    def items(row: RunRecord) -> list[tuple[ItemInput, ItemOutput]]:
        return [(trace.input, trace.output) for trace in traces[row.row]]

    a, b = product(runs, left), product(runs, right)
    report = _report(a, b, items(a), items(b))
    return f"Local run {projected.run_id} (unverified)\n{report}"


def _summary(run: RunRecord, items: Sequence[tuple[ItemInput, ItemOutput]], total: int) -> str:
    details = [r for _, output in items for r in output.repeats]
    counts = Counter(r.verdict for r in details)
    models = sorted({model for r in details for model in (r.actual_models or ("unknown",))})
    sources = sorted({r.cost_source.value if r.cost_source else "unknown" for r in details})
    return (
        f"{run.row}  pass {counts[Verdict.PASS]}  fail {counts[Verdict.FAIL]}  NA {counts[Verdict.NA]}  "
        f"invalid {counts[Verdict.INVALID]}  ungraded {counts[Verdict.UNGRADED]}  missing {total - len(details)}  "
        f"cost source {', '.join(sources) or 'unknown'}  actual models {', '.join(models) or 'unknown'}"
    )


def paired_report(
    left: RunRecord,
    right: RunRecord,
    left_items: Sequence[tuple[ItemInput, ItemOutput]],
    right_items: Sequence[tuple[ItemInput, ItemOutput]],
) -> str:
    """Require upload verification for both tracked experiments."""
    for row in (left, right):
        if row.scores.get(VERIFIED) != 1:
            raise ValueError(f"{row.name} is not a verified product experiment")
    return _report(left, right, left_items, right_items)


def _report(
    left: RunRecord,
    right: RunRecord,
    left_items: Sequence[tuple[ItemInput, ItemOutput]],
    right_items: Sequence[tuple[ItemInput, ItemOutput]],
) -> str:
    """Reconstruct every planned repeat, including repeats missing on both sides."""
    for row in (left, right):
        if row.metadata.get("validity_control") != "false":
            raise ValueError(f"{row.name} is not a product experiment")
    meta = left.metadata
    if not meta.get("harness") or not right.metadata.get("harness") or meta["harness"] == right.metadata["harness"]:
        raise ValueError("choose two different harnesses")
    if meta.get("judge_stop") or right.metadata.get("judge_stop"):
        raise ValueError("cannot pair a run with a judge stop")
    for field in (
        "run_id",
        "judge_policy",
        "judge",
        "judge_identity",
        "repeats",
        "planned_task_sha256",
        "parallax_head",
        "parallax_version",
        "isolation",
    ):
        if meta.get(field) != right.metadata.get(field):
            raise ValueError(f"{field} differs between products")
        if field not in ("judge_identity", "parallax_head") and not meta.get(field):
            raise ValueError(f"missing {field}")
    repeats = int(meta["repeats"])
    if repeats < 1:
        raise ValueError("expected positive repeats")
    identity = json.dumps([meta["judge_policy"], meta["judge"], meta.get("judge_identity")])
    versions: dict[str, int] = {}
    tasks: set[tuple[str, str]] = set()

    def outcomes(run: RunRecord, items: Sequence[tuple[ItemInput, ItemOutput]]) -> list[Outcome]:
        versions_meta = json.loads(run.metadata.get("harness_versions", "[]"))
        configs = json.loads(run.metadata.get("config_hashes", "[]"))
        rows = []
        for item, output in items:
            if versions.setdefault(item.task_id, item.task_version) != item.task_version:
                raise ValueError(f"task version differs for {item.task_id}")
            if versions_meta != [output.harness_version] or configs != [output.config_hash]:
                raise ValueError(f"harness version or config drift for {run.row}")
            for r in output.repeats:
                if r.harness_version != output.harness_version or r.config_hash != output.config_hash:
                    raise ValueError(f"harness version or config drift for {run.row}")
                key = TrialKey(item.task_id, r.task_sha256 or "", r.repeat)
                tasks.add((key.task_id, key.task_hash))
                rows.append(Outcome(key, r.verdict, identity))
        return rows

    a, b = outcomes(left, left_items), outcomes(right, right_items)
    if planned_task_sha256(tasks) != meta["planned_task_sha256"]:
        raise ValueError("task evidence differs from the plan (missing task or changed hash)")
    plan = (TrialKey(task, digest, i) for task, digest in sorted(tasks) for i in range(repeats))
    result = compare(plan, a, b, judge_identity=identity)
    total = len(result.pairs)
    lines = [
        f"Product comparison  {left.row} minus {right.row}  paired {result.paired}/{total}",
        _summary(left, left_items, total),
        _summary(right, right_items, total),
    ]
    if result.delta is None or result.interval is None:
        lines.append("Incomplete coverage, pass@1 delta withheld")
    else:
        lo, hi = result.interval
        lines.append(f"Pass@1 delta {result.delta:+.1%} (task-clustered 95% CI {lo:+.1%} to {hi:+.1%})")
    for pair in result.pairs:
        if pair.left != pair.right or pair.left not in (Verdict.PASS, Verdict.FAIL):
            lines.append(f"{pair.key.task_id} #{pair.key.repeat}  {pair.left or 'missing'} / {pair.right or 'missing'}")
    return "\n".join(lines)
