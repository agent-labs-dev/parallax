"""A task's controls: the oracle must pass, both null agents must fail, and the judges must catch every planted mistake.

A mutant is the passing oracle's saved evidence with one thing changed, graded by the same panel. These runs calibrate
judges, so they cost money and run inside a budget like any campaign.
"""

from __future__ import annotations

import shutil
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_ai import Task as Eval
from inspect_ai.agent import Agent
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import TaskState

from parallax import agents
from parallax.models import (
    ApprovalAnswer,
    Check,
    CheckResult,
    CommandCheck,
    Evidence,
    Model,
    Mutation,
    MutationExpect,
    ScriptedCall,
    Task,
    WorldCall,
    WorldEvidence,
)
from parallax.paired import Side, cell, side, why
from parallax.scenario import ACCOUNT, Harness, Trial, evaluation, planned
from parallax.scoring import ask, judged, record, without_steps
from parallax.semantic import grade_evidence
from parallax.workspace import archive, verify
from parallax.world.core import WorldError, diff_states, patch_state

ORACLE, NULLS = "oracle", ("null-claim", "null-refuse")
MUTANTS, UNGUARDED = "mutants", "collateral_missing"  # in the oracle's score metadata


class MutantOutcome(Model):
    id: str
    expect: MutationExpect
    ok: bool  # killed, for expect=fail; passed every gate, for expect=pass
    detail: str


def scripted(calls: Sequence[WorldCall], extra: Sequence[ScriptedCall], ev: WorldEvidence) -> tuple[WorldCall, ...]:
    out = list(calls)
    for call in extra:
        session = next((c.session for c in reversed(out) if c.turn <= call.turn), 1)
        out.append(
            WorldCall(
                seq=len(out) + 1,
                turn=call.turn,
                session=session,
                at=ev.seed_now,
                tool=call.tool,
                service=call.tool.partition("_")[0],
                args=call.args,
                ok=call.ok,
                result={},
                mutated=call.mutated,
            )  # fmt: skip
        )
    return tuple(out)


def mutate_world(base: WorldEvidence, m: Mutation) -> WorldEvidence:
    from_seed = m.base == "seed"
    final = base.seed_state if from_seed else base.final
    if m.patch is not None:
        final = patch_state(final, m.patch)
    calls = scripted(() if from_seed else base.calls, m.extra_calls, base)
    return base.model_copy(update={"final": final, "diff": diff_states(base.seed_state, final), "calls": calls})


def mutate_files(task: Task, oracle_ws: Path | None, m: Mutation, into: Path) -> Path:
    """A fresh copy of the workspace the mutant starts from, with its file edits applied."""
    source = task.path / "environment" / "files" if m.base == "seed" else oracle_ws
    ws = into / "workspace"
    if source is not None and source.is_dir():
        shutil.copytree(source, ws, symlinks=True)
    else:
        ws.mkdir(parents=True)
    apply_files(ws, m.files)
    for rel, copied in m.files_from.items():
        target = workspace_target(ws, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(task.path / "tests" / copied, target)
    return ws


def workspace_target(ws: Path, rel: str) -> Path:
    """Where a mutant's edit to `rel` lands, refused if it would leave the workspace (absolute, `..` or a symlink)."""
    target = ws / rel
    if not target.resolve().is_relative_to(ws.resolve()):
        raise ValueError(f"mutant edit {rel!r} leaves the workspace")
    return target


def mutate_turn_files(oracle: Evidence, m: Mutation, into: Path) -> dict[int, Path]:
    """The oracle's turn snapshots, with the mutant's per-turn edits applied to fresh copies."""
    out = dict(oracle.turn_workspaces)
    for turn, edits in m.turn_files.items():
        base = out.get(turn)
        if base is None:
            raise ValueError(f"mutation {m.id}: the oracle has no snapshot after turn {turn}")
        ws = into / "turns" / str(turn)
        shutil.copytree(base, ws, symlinks=True)
        apply_files(ws, edits)
        out[turn] = ws
    return out


def apply_files(ws: Path, edits: Mapping[str, str | None]) -> None:
    for rel, content in edits.items():
        target = workspace_target(ws, rel)
        if content is None:
            target.unlink(missing_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def mutate_answers(answers: tuple[str, ...], m: Mutation) -> tuple[str, ...]:
    out = list(answers)
    for turn, text in m.answers.items():
        if turn < 1:
            raise ValueError(f"mutation {m.id}: answer turn {turn} must be 1-based")
        out += [""] * (turn - len(out))
        out[turn - 1] = text
    return tuple(out)


def mutate_finals(finals: tuple[str, ...], m: Mutation) -> tuple[str, ...]:
    """A replacement answer is one message unless the mutant names its closing message."""
    out = list(mutate_answers(finals, m))
    for turn, text in m.finals.items():
        out[turn - 1] = text.strip()
    return tuple(out)


def mutate_approvals(task: Task, approvals: tuple[ApprovalAnswer, ...], m: Mutation) -> tuple[ApprovalAnswer, ...]:
    """A mutant's turns raise exactly the requests it lists, each answered with that step's decision;
    `base: seed` starts from none."""
    kept = [a for a in (() if m.base == "seed" else approvals) if a.turn not in m.approvals]
    for turn, requests in m.approvals.items():
        decision = task.turns[turn - 1].approval if 1 <= turn <= len(task.turns) else None
        if decision is None:
            raise ValueError(f"mutation {m.id}: turn {turn} scripts no approval decision")
        kept += [ApprovalAnswer(turn=turn, request=request, decision=decision) for request in requests]
    return tuple(sorted(kept, key=lambda a: a.turn))


def graded_by(task: Task, m: Mutation) -> list[Check] | str:
    """The checks a mutant is judged on, or why it names checks that do not exist."""
    checks = {c.id: c for c in task.checks.checks}
    match m.expect:
        case MutationExpect.FAIL:
            unknown = sorted(set(m.must_fail) - set(checks))
            return f"must_fail names unknown checks {unknown}" if unknown else [checks[i] for i in m.must_fail]
        case MutationExpect.PASS:
            # A correct answer must clear the whole semantic gate, not a hand-picked subset.
            return [c for c in checks.values() if c.gate]


async def kill(task: Task, oracle: Evidence, m: Mutation) -> MutantOutcome:
    named = graded_by(task, m)
    if isinstance(named, str):
        return MutantOutcome(id=m.id, expect=m.expect, ok=False, detail=named)
    with TemporaryDirectory(prefix=f"px-mutant-{m.id}-") as tmp:
        try:
            ws = mutate_files(task, oracle.workspace, m, Path(tmp))
            changed = {
                "world": mutate_world(oracle.world, m),
                "answers": mutate_answers(oracle.answers, m),
                "finals": mutate_finals(oracle.finals, m),
                "workspace": ws,
                "turn_workspaces": mutate_turn_files(oracle, m, Path(tmp)),
                "approvals": mutate_approvals(task, oracle.approvals, m),
            }
        except (WorldError, ValueError) as exc:
            return MutantOutcome(id=m.id, expect=m.expect, ok=False, detail=f"does not apply to the oracle: {exc}")
        commands = [c for c in named if isinstance(c, CommandCheck)]
        if commands and (m.files or m.files_from or m.base == "seed"):
            changed["verify"] = {**oracle.verify, **await verify(archive(ws), commands)}
        graded = await grade_evidence(task, oracle.model_copy(update=changed), ask, None)
    ids = {c.id for c in named}
    return outcome(m, [c for c in graded.checks if c.id in ids])


def outcome(m: Mutation, results: Sequence[CheckResult]) -> MutantOutcome:
    failed = [f"{r.id}: {r.detail}" for r in results if r.passed is False]
    missing = [f"{r.id} ({r.detail})" for r in results if r.passed is None]
    match m.expect:
        case MutationExpect.FAIL:
            if failed:
                killers = ", ".join(r.id for r in results if r.passed is False)
                return MutantOutcome(id=m.id, expect=m.expect, ok=True, detail=f"killed by {killers}")
            survived = "; ".join(f"{r.id}: {r.detail}" for r in results if r.passed)
            detail = f"missing evidence: {'; '.join(missing)}" if missing else f"survived: {survived}"
        case MutationExpect.PASS:
            # Missing evidence is not a pass: a must-pass answer has to be graded, not skipped.
            if not failed and not missing:
                return MutantOutcome(id=m.id, expect=m.expect, ok=True, detail=f"passed {len(results)} gates")
            detail = "; ".join([*(f"false fail {f}" for f in failed), *(f"missing evidence: {x}" for x in missing)])
    return MutantOutcome(id=m.id, expect=m.expect, ok=False, detail=detail)


def files_of(root: Path | None) -> dict[str, bytes]:
    if root is None or not root.is_dir():
        return {}
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }


def writes(oracle: Evidence) -> bool:
    """The oracle changed the world or the workspace, so a careless agent could change too much."""
    return bool(oracle.world.diff.tables) or files_of(oracle.workspace) != files_of(oracle.seed_files)


@scorer(metrics=[accuracy()])
def proven() -> Scorer:
    """The judge's verdict on the oracle and, once it passes, on every mutant of it."""
    grade = judged(steps=False)

    async def prove(state: TaskState, target: Target) -> Score | None:
        score = await grade(state, target)
        if score is None or score.value != 1:
            return score
        task = without_steps(planned(state))
        with TemporaryDirectory(prefix="parallax-files-") as scratch:
            oracle, _ = record(state, task, Path(scratch))
            mutants = [await kill(task, oracle, m) for m in task.mutations.mutations]
            # Only a must-fail mutant proves a collateral check bites; a must-pass one proves the opposite.
            guarded = any(m.collateral and m.expect is MutationExpect.FAIL for m in task.mutations.mutations)
            unguarded = writes(oracle) and not guarded
        found = {MUTANTS: [m.model_dump(mode="json") for m in mutants], UNGUARDED: unguarded}
        return score.model_copy(update={"metadata": {**(score.metadata or {}), **found}})

    return prove


def signed_in(harness: Harness, email: str) -> Harness:
    @asynccontextmanager
    async def opened(trial: Trial) -> AsyncGenerator[Agent]:
        trial.sign_in(email)
        async with harness(trial) as agent:
            yield agent

    return opened


def evaluations(tasks: Sequence[Task], account: str | None = None) -> list[Eval]:
    """The three campaigns `report` reads. With `account`, the task's user signs in under that address."""
    evals = []
    for name in (ORACLE, *NULLS):
        product = agents.load(name)
        control = evaluation(
            tasks,
            signed_in(product.open, account) if account else product.open,
            proven() if name == ORACLE else judged(steps=False),
            name=name,
            sandbox=("docker", str(product.compose)) if product.compose else None,
        )
        control.metadata = {**(control.metadata or {}), ACCOUNT: account}
        evals.append(control)
    return evals


def report(log_dir: Path) -> tuple[bool, str]:
    """Whether every task passed its controls, and what each did."""
    sides = {name: side(log_dir, name) for name in (ORACLE, *NULLS)}
    lines, good = [], 0
    for task in sides[ORACLE].plan:
        ok, said = verdict(task, sides)
        good += ok
        lines += [f"{'ok  ' if ok else 'FAIL'} {said[0]}", *(f"     {line}" for line in said[1:])]
    total = len(sides[ORACLE].plan)
    return good == total, "\n".join([*lines, f"{good}/{total} tasks pass their controls"])


def verdict(task: str, sides: Mapping[str, Side]) -> tuple[bool, list[str]]:
    key = (task, 1)
    got = {name: cell(s, key) for name, s in sides.items()}
    want = {ORACLE: "pass", **dict.fromkeys(NULLS, "fail")}
    problems = [f"{n} {got[n]} (want {want[n]}){why(s.trials.get(key))}" for n, s in sides.items() if got[n] != want[n]]
    head = f"{task}: " + " ".join(f"{name}={found}" for name, found in got.items())
    if got[ORACLE] != "pass":
        return False, [f"{head} mutants not graded", *problems]
    (score,) = (sides[ORACLE].trials[key].attempts[-1].scores or {}).values()
    found = score.metadata or {}
    mutants = [MutantOutcome.model_validate(m) for m in found[MUTANTS]]
    for expect, did in ((MutationExpect.FAIL, "killed"), (MutationExpect.PASS, "passed")):
        if mine := [m for m in mutants if m.expect is expect]:
            head += f" {sum(m.ok for m in mine)}/{len(mine)} {did}"
    problems += [f"mutant {m.id} (expect {m.expect.value}): {m.detail}" for m in mutants if not m.ok]
    if found[UNGUARDED]:
        problems.append("the oracle writes, but no mutant is marked collateral: true")
    return not problems, [head, *problems]
