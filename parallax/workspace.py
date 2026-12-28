"""What an agent left in its sandbox's /workspace, saved in the sample so files can be judged from the log alone.

Command checks run in a second container of the same sample, the compose service `verify`, on a copy of the saved
files. The agent never shares a container with them.
"""

from __future__ import annotations

import base64
import io
import logging
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path

from inspect_ai.util import SandboxEnvironment, sandbox

from parallax.models import CommandCheck, CommandOutcome, FileCheck, Task, Turn

logger = logging.getLogger(__name__)

WORKSPACE = "/workspace"
VERIFY = "verify"
ARCHIVE = "/tmp/parallax-workspace.tar.gz"
CHECK_USER = "nobody"
OUTPUT_CHARS = 20_000  # a check's output is evidence kept with the trial, not a log dump


def seed_files(task: Task) -> dict[str, str]:
    """Sandbox path -> host path of every file the task starts with. One a turn attaches comes with that turn."""
    root = task.path / "environment" / "files"
    later = {root / a.path for turn in task.turns for a in turn.attachments}
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and p not in later]
    return {f"{WORKSPACE}/{p.relative_to(root).as_posix()}": str(p) for p in files}


async def attach(task: Task, turn: Turn) -> tuple[str, ...]:
    """Put the turn's attachments in the sandbox, and name them as the user's message does."""
    names = []
    for attachment in turn.attachments:
        source = task.path / "environment" / "files" / attachment.path
        names.append(f"attachments/{source.name}")
        await sandbox().write_file(f"{WORKSPACE}/{names[-1]}", source.read_bytes())
    return tuple(names)


def snapshot_turns(task: Task) -> frozenset[int]:
    """The turns some check reads the files after, besides the last."""
    return frozenset(c.turn for c in task.checks.checks if isinstance(c, FileCheck) and c.turn is not None)


async def snapshot() -> str:
    """The workspace as a base64 .tar.gz. Raises when it cannot be read whole."""
    done = await sandbox().exec(["tar", "-czf", ARCHIVE, "-C", WORKSPACE, "."], timeout=120)
    if not done.success:
        raise RuntimeError(f"workspace snapshot failed: {done.stderr.strip()}")
    return base64.b64encode(await sandbox().read_file(ARCHIVE, text=False)).decode()


def archive(root: Path) -> str:
    """Files on this machine, in the form `snapshot` saves."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        tar.add(root, arcname=".")
    return base64.b64encode(out.getvalue()).decode()


def restore(archive: str, out: Path) -> Path:
    out.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(archive)), mode="r:gz") as tar:
        tar.extractall(out, filter=tolerant)
    return out


def tolerant(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """The `data` filter, but a member it rejects (a link out of the workspace, say) is skipped, not fatal."""
    try:
        return tarfile.data_filter(member, dest)
    except tarfile.FilterError as exc:
        logger.warning("snapshot: skipped %s: %s", member.name, exc)
        return None


async def verify(archive: str, checks: Sequence[CommandCheck]) -> dict[str, CommandOutcome]:
    """Run each command check on its own fresh copy of the saved files."""
    if not checks:
        return {}
    try:
        box = sandbox(VERIFY)
        await box.write_file(ARCHIVE, base64.b64decode(archive))
    except Exception as exc:  # no such service, or its container is gone: missing evidence, not a failed check
        return {
            c.id: CommandOutcome(exit=None, stdout="", stderr="", error=f"no verify sandbox: {exc}") for c in checks
        }
    return {c.id: await run_check(box, c) for c in checks}


async def run_check(box: SandboxEnvironment, check: CommandCheck) -> CommandOutcome:
    # A check may run code the agent wrote. It has no rights outside its own copy and leaves no process behind, so it
    # cannot reach the saved files or the tools the next check uses.
    fresh = (
        f"rm -rf {WORKSPACE} && mkdir -p {WORKSPACE} && tar -xzf {ARCHIVE} -C {WORKSPACE}"
        f" && chown -R {CHECK_USER} {WORKSPACE}"
    )
    try:
        await box.exec(["sh", "-c", "kill -9 -1"], user=CHECK_USER, timeout=30)
        ready = await box.exec(["sh", "-c", fresh], timeout=120)
        if not ready.success:
            return CommandOutcome(exit=None, stdout="", stderr="", error=f"no files to check: {ready.stderr.strip()}")
        started = time.monotonic()
        try:
            done = await box.exec(
                list(check.run), cwd=WORKSPACE, user=CHECK_USER, timeout=check.timeout_s, timeout_retry=False
            )
        except TimeoutError:
            if time.monotonic() - started < check.timeout_s:  # the sandbox stopped answering, not the check
                raise
            return CommandOutcome(exit=None, stdout="", stderr=f"[timeout after {check.timeout_s}s]", error=None)
    except Exception as exc:
        return CommandOutcome(exit=None, stdout="", stderr="", error=f"check could not run: {exc}")
    return CommandOutcome(
        exit=done.returncode, stdout=done.stdout[-OUTPUT_CHARS:], stderr=done.stderr[-OUTPUT_CHARS:], error=None
    )
