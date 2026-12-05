"""`parallax report`: one recorded run as Markdown, for a step summary, a pull request or an issue.

It reads the run back from Langfuse, the same records `parallax show` and `parallax compare` use,
and lists every trial that did not pass with why: the checks that failed, or the trial's status
when it was invalid. Langfuse keeps neither a failed check's detail (a judged check's is the judge's
reasoning) nor an invalid reason, only that reason's hash, because the text can quote the agent's
work; `--reasons` reads both from the item's evidence zip, for a repository where everyone who can
read the report may read the evidence.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from parallax.models import Verdict
from parallax.track.compare import RunRecord
from parallax.track.projection import ItemInput, ItemOutput, RepeatDetail

RESULTS = "results.jsonl"  # the item's result rows inside its evidence zip (upload.Evidence)


@dataclass(frozen=True)
class Trial:
    task_id: str
    task_version: int
    repeat: RepeatDetail

    @property
    def task(self) -> str:
        return f"{self.task_id}@v{self.task_version}"


def trials_of(items: Sequence[tuple[ItemInput, ItemOutput]]) -> list[Trial]:
    return [
        Trial(task.task_id, task.task_version, repeat)
        for task, output in sorted(items, key=lambda item: (item[0].task_id, item[0].task_version))
        for repeat in sorted(output.repeats, key=lambda r: r.repeat)
    ]


@dataclass(frozen=True)
class Reasons:
    """What `--reasons` quotes from evidence zips."""

    invalid: Mapping[str, str] = field(default_factory=dict)  # by the hash Langfuse records for the reason
    failed: Mapping[tuple[str, int, int, str], str] = field(default_factory=dict)  # (task, version, repeat, check)

    def __or__(self, other: Reasons) -> Reasons:
        return Reasons({**self.invalid, **other.invalid}, {**self.failed, **other.failed})


def evidence_reasons(zip_bytes: bytes) -> Reasons:
    """An evidence zip's invalid reasons, and the detail of every failed check of each trial's selected attempt."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        if RESULTS not in archive.namelist():
            return Reasons()
        lines = archive.read(RESULTS).decode().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    # Every attempt keeps its row, in order; the last for a trial is the one Langfuse reports (track.rows).
    selected = {(r["task_id"], r["task_version"], r["repeat"]): r for r in rows}
    return Reasons(
        invalid={hashlib.sha256(r.encode()).hexdigest(): r for row in rows if (r := row.get("invalid_reason"))},
        failed={
            (*trial, c["id"]): c["detail"]
            for trial, row in selected.items()
            for c in row["checks"]
            if c["passed"] is False and not c["advisory"]
        },
    )


def extract_evidence(zip_bytes: bytes, dest: Path) -> None:
    """Unpack an item's evidence zip (its trials' trajectories, logs and ledgers) into `dest`."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        archive.extractall(dest)  # zipfile drops absolute and `..` path parts itself


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def why(trial: Trial, reasons: Reasons) -> str:
    repeat = trial.repeat
    if repeat.verdict is Verdict.NA:
        return "not applicable to this harness"
    if repeat.verdict is Verdict.UNGRADED:
        return "not graded"
    if repeat.verdict is Verdict.INVALID:
        status = repeat.status.value if repeat.status is not None else "no status"
        reason = repeat.invalid_reason or reasons.invalid.get(repeat.invalid_reason_sha256 or "")
        return cell(f"{status}: {reason}" if reason else status)
    failed = [c.id for c in repeat.checks or () if c.passed is False and not c.advisory]
    if not failed:
        return "no failing check recorded"
    details = [reasons.failed.get((trial.task_id, trial.task_version, repeat.repeat, c)) for c in failed]
    return "failed " + ", ".join(f"`{c}`: {cell(d)}" if d else f"`{c}`" for c, d in zip(failed, details, strict=True))


def render(
    run: RunRecord,
    items: Sequence[tuple[ItemInput, ItemOutput]],
    links: Iterable[tuple[str, str]],
    reasons: Reasons | None = None,
) -> str:
    trials = trials_of(items)
    counts = Counter(t.repeat.verdict for t in trials)
    tally = ", ".join(f"{counts[v]} {v.value}" for v in Verdict if counts[v]) or "no trials"
    known = [t.repeat.cost_usd for t in trials if t.repeat.cost_usd is not None]
    unknown = len(trials) - len(known)
    if not known:
        cost = "cost unknown"
    else:
        cost = f"{sum(known):.2f} USD" + (f", cost unknown for {unknown} of them" if unknown else "")
    lines = [
        f"#### Results: `{run.metadata.get('run_id', run.name)}` ({run.row.replace('|', '/')})",
        "",
        f"**{tally}** of {len(trials)} trials over {len(items)} tasks, {cost}.",
        "",
    ]
    if missed := [t for t in trials if t.repeat.verdict is not Verdict.PASS]:
        lines += ["| Task | Trial | Result | Why |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {t.task} | #{t.repeat.repeat} | {t.repeat.verdict.value} | {why(t, reasons or Reasons())} |"
            for t in missed
        ]
        lines.append("")
    lines.append(" · ".join(f"[{label}]({url})" for label, url in links))
    return "\n".join(lines) + "\n"
