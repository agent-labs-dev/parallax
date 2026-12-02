"""The carry job reuses a heavy verdict only while the trunk leaves the PR's files alone and lint passed."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GH = """#!/usr/bin/env bash
if [[ "$*" == *"check-runs?"* ]]; then
  printf '100\\thyprland-box\\tsuccess\\n101\\ttest\\tsuccess\\n'
fi
"""


def _carried(tmp_path: Path, trunk_file: str | None) -> bool:
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    def commit(message: str) -> str:
        git("add", ".")
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Carry Test")
    git("config", "user.email", "carry@example.test")
    git("remote", "add", "origin", str(origin))
    (repo / "policy.py").write_text("LIMIT = 10\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "notes.md").write_text("notes\n")
    (repo / "app.py").write_text("from policy import LIMIT\nassert 1 <= LIMIT\n\n\n\nprint(LIMIT)\n")
    commit("baseline")
    git("switch", "-qc", "feature")
    (repo / "app.py").write_text("from policy import LIMIT\nassert 8 <= LIMIT\n\n\n\nprint(LIMIT)\n")
    before = commit("the PR")
    git("switch", "-q", "main")
    if trunk_file:
        path = repo / trunk_file
        if trunk_file == "app.py":
            path.write_text(path.read_text() + "# trunk\n")
        else:
            path.write_text("LIMIT = 5\n" if trunk_file.endswith(".py") else "changed\n")
        commit("trunk moves")
    git("push", "-q", "origin", "main", "feature")
    git("switch", "-q", "feature")
    git("rebase", "-q", "main")
    if not trunk_file:
        git("commit", "-q", "--amend", "-m", "the PR, reworded")
    after = git("rev-parse", "HEAD")

    tools = tmp_path / "bin"
    tools.mkdir()
    gh = tools / "gh"
    gh.write_text(GH)
    gh.chmod(0o755)
    carry = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]["carry"]
    script = next(step["run"] for step in carry["steps"] if step.get("id") == "carry")
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
            "GH_TOKEN": "test-token",
            "REPO": "example/project",
            "BEFORE": before,
            "AFTER": after,
            "BASE_REF": "main",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return "carried=true" in output.read_text()


@pytest.mark.parametrize(
    ("trunk_file", "carried"),
    [("app.py", False), ("policy.py", True), ("docs/notes.md", True), (None, True)],
)
def test_carry_unless_the_trunk_changed_a_file_the_pr_changes(
    tmp_path: Path, trunk_file: str | None, carried: bool
) -> None:
    assert _carried(tmp_path, trunk_file) is carried


def test_carry_waits_for_lint() -> None:
    # A failed or skipped lint skips the carry job, so `carried` stays unset and the heavy jobs run.
    carry = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]["carry"]
    assert carry["needs"] == "lint"
