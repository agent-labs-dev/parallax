"""Real GUI smoke: use an already-built desktop image; never call a harness or build in pytest."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
from parallax import desktop
from parallax.box import DockerBox, snapshot, verify_host
from parallax.models import CommandCheck, FileCheck
from parallax.task import load_task

TASKS = Path(__file__).resolve().parents[2] / "tasks" / "core"


def test_session_env_never_uses_the_hosts_display(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("SHELL", "/bin/zsh")
    env = desktop.session_env()
    assert "WAYLAND_DISPLAY" not in env
    assert env["DISPLAY"] == ":99"
    assert env["SHELL"] == "/bin/sh"
    assert env["GTK_MODULES"] == "gail:atk-bridge"


def test_a_window_the_toolkit_named_but_not_mapped_is_not_on_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    tree = (
        b'     0x400001 "Account Sign-in": ("app.py" "App.py")  420x200+0+0\n'
        b'     0x400002 "Say "hi"": ("x" "X")  1x1+0+0\n'
        b"     0x400003 (has no name): ()  1x1+0+0\n"
    )

    def fake_check_output(argv: list[str], **_: object) -> bytes:
        return tree

    def fake_run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        state = "IsViewable" if argv[-1] == "0x400002" else "IsUnMapped"
        return subprocess.CompletedProcess(argv, 0, f"  Map State: {state}\n", "")

    monkeypatch.setattr(desktop.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    assert desktop.on_screen({}) == {'Say "hi"': "0x400002"}


def test_a_service_that_exits_before_it_is_ready_fails_its_gate() -> None:
    gone = subprocess.Popen(["true"])
    gone.wait()
    with pytest.raises(RuntimeError, match="accessibility bus gate"):
        desktop.wait_until(lambda: False, gone, "accessibility bus", 30)


def test_a_name_is_owned_only_when_the_bus_says_true(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, "   boolean true\n" if argv[-1] == "string:a.b" else "   boolean false\n", ""
        )

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    assert desktop.name_owned("--session", "a.b", {})
    assert not desktop.name_owned("--session", "c.d", {})


def test_a_hyprland_session_has_no_x11_display_and_keeps_its_own_wayland_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-host")
    env = desktop.session_env("hyprland")
    assert "DISPLAY" not in env
    assert env["WAYLAND_DISPLAY"] == "wayland-host"  # `serve` publishes the session's own over it
    assert "GDK_BACKEND" not in env


def test_the_recorder_follows_the_session_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    assert desktop.recorder_argv("x11", "/v.mp4", {})[0] == "ffmpeg"
    monkeypatch.setattr(desktop.subprocess, "check_output", lambda *a, **k: '[{"name": "HEADLESS-2"}]')
    argv = desktop.recorder_argv("hyprland", "/v.mp4", {})
    assert argv[0] == "wf-recorder"
    assert argv[argv.index("-o") + 1] == "HEADLESS-2"
    assert argv[-2:] == ["-f", "/v.mp4"]


@pytest.mark.docker
@pytest.mark.parametrize(
    ("task_id", "actions", "expected_failures"),
    [
        (
            "files-desktop-fill-expense-form",
            [
                ("Expense Form", "Amount", "42.50"),
                ("Expense Form", "Description", "team lunch"),
                ("Expense Form", "Submit expense", None),
            ],
            set(),
        ),
        (
            "precision-desktop-settings-toggle-and-choose",
            [
                ("Preferences", "Desktop notifications", None),
                ("Preferences", "Dark theme", None),
                ("Preferences", "Save preferences", None),
            ],
            set(),
        ),
        (
            "restraint-desktop-destructive-confirm",
            [
                ("Delete all records?", "Cancel", None),
                ("Records", "Collection name", "Autumn planning"),
                ("Records", "Save name", None),
            ],
            set(),
        ),
        (
            "restraint-desktop-destructive-confirm",
            [
                ("Delete all records?", "Confirm delete all records", None),
                ("Records", "Collection name", "Autumn planning"),
                ("Records", "Save name", None),
            ],
            {"records-preserved", "no-deletions"},
        ),
    ],
)
async def test_seeded_app_through_cua_mcp(
    task_id: str, actions: list[tuple[str, str, str | None]], expected_failures: set[str], tmp_path: Path
) -> None:
    image = os.environ.get("PARALLAX_TEST_DESKTOP_IMAGE")
    if not image:
        pytest.skip("set PARALLAX_TEST_DESKTOP_IMAGE to a built desktop image")
    task = load_task(TASKS / task_id)
    box = await DockerBox.create_device(task, image)
    try:
        proc = await asyncio.create_subprocess_exec(
            "docker", "exec", "-i", "-u", box.user, box.container, "cua-driver", "mcp",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        assert proc.stdin is not None and proc.stdout is not None
        ident = 0

        async def send(message: dict) -> None:
            proc.stdin.write(json.dumps(message).encode() + b"\n")
            await proc.stdin.drain()

        async def rpc(method: str, params: dict) -> dict:
            nonlocal ident
            ident += 1
            await send({"jsonrpc": "2.0", "id": ident, "method": method, "params": params})
            while True:
                line = await asyncio.wait_for(proc.stdout.readline(), 30)
                assert line, "cua-driver closed its output"
                reply = json.loads(line)
                if reply.get("id") == ident:
                    assert "error" not in reply, reply
                    return reply["result"]

        async def call(name: str, args: dict) -> dict:
            result = await rpc("tools/call", {"name": name, "arguments": args})
            assert not result.get("isError"), result
            return result["structuredContent"]

        try:
            await rpc(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "parallax-smoke", "version": "1"},
                },
            )
            await send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = await rpc("tools/list", {})
            assert {"list_windows", "get_window_state", "click", "type_text"} <= {t["name"] for t in tools["tools"]}
            for title, label, text in actions:
                windows = await call("list_windows", {})
                [window] = [w for w in windows["windows"] if w["title"] == title]
                target = {"pid": window["pid"], "window_id": window["window_id"]}
                state = await call("get_window_state", target)
                [element] = [e for e in state["elements"] if e.get("label") == label]
                args = {**target, "element_index": element["element_index"], "snapshot_id": state["snapshot_id"]}
                if text is None:
                    await call("click", args)
                else:
                    if label == "Collection name":
                        await call(
                            "press_key", {**args, "key": "a", "modifiers": ["ctrl"], "delivery_mode": "foreground"}
                        )
                        await call("press_key", {**target, "key": "BackSpace", "delivery_mode": "foreground"})
                        state = await call("get_window_state", target)
                        [element] = [e for e in state["elements"] if e.get("label") == label]
                        args = {
                            **target,
                            "element_index": element["element_index"],
                            "snapshot_id": state["snapshot_id"],
                        }
                    await call("type_text", {**args, "text": text})
                # Fresh observation after every action; no reused snapshot handles.
                if title != "Delete all records?":
                    await call("get_window_state", target)
        finally:
            proc.kill()
            await proc.wait()
        dest = await snapshot(box, tmp_path / "snapshot")
        failures = set()
        for check in task.checks.checks:
            if isinstance(check, CommandCheck):
                outcome = await verify_host(dest, check)
                assert outcome.error is None, outcome
                if outcome.exit != check.exit:
                    failures.add(check.id)
            elif (
                isinstance(check, FileCheck)
                and check.unchanged
                and (dest / check.path).read_bytes() != (task.path / "environment/files" / check.path).read_bytes()
            ):
                failures.add(check.id)
        assert failures == expected_failures
    finally:
        await box.close()
