"""Run one task natively on Inspect AI with a scripted control in a Docker sandbox, and print what the log holds.

A script, not a test module: `test_scenario.py` starts it in a fresh process, where importing the Parallax runner fails.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from functools import partial
from importlib.abc import MetaPathFinder
from pathlib import Path

BANNED = {f"parallax.{m}" for m in (
    "runner", "trials", "scheduling", "inspect_ai", "services", "box", "meter", "egress", "lifecycle", "recording",
    "controls", "planning")}  # fmt: skip


class Guard(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in BANNED:
            raise ImportError(f"the native path imported the old engine: {name}")
        return None


sys.meta_path.insert(0, Guard())

import yaml  # noqa: E402
from inspect_ai import eval as run_eval  # noqa: E402
from inspect_ai import score as rescore  # noqa: E402
from inspect_ai.agent import AgentState, BridgedToolsSpec, agent, sandbox_agent_bridge  # noqa: E402
from inspect_ai.log import read_eval_log  # noqa: E402
from inspect_ai.model import ModelOutput  # noqa: E402
from inspect_ai.scorer import Score, Target, accuracy, scorer  # noqa: E402
from inspect_ai.util import sandbox  # noqa: E402
from parallax import extensions  # noqa: E402
from parallax.harnesses.oracle import substitute  # noqa: E402
from parallax.scenario import COMPLETE, SOURCE, Trial, evaluation, evidence  # noqa: E402
from parallax.task import load_task  # noqa: E402

COMPOSE = Path(__file__).parent / "fixtures" / "native-compose.yaml"
# The bundled benchmark extensions import the runner's box and egress code; no task here uses one.
extensions.task_extensions = dict


@asynccontextmanager
async def scripted(trial: Trial, fault: str = ""):
    """Replays solution/oracle.yaml from inside the sandbox, over the bridged MCP server."""
    spec = yaml.safe_load((trial.task.path / "solution" / "oracle.yaml").read_text())["steps"]
    saved: dict = {}
    if fault == "start":
        raise RuntimeError("injected: product failed to start")
    tools = [BridgedToolsSpec(name="world", tools=trial.tools, require_proposal=False)]
    async with sandbox_agent_bridge(bridged_tools=tools) as bridge:
        found = bridge.mcp_server_configs[0]
        # busybox tries ::1 alone for localhost, and the proxy listens on IPv4
        server = found.model_copy(update={"url": found.url.replace("localhost", "127.0.0.1")})
        await listening(server.url)

        @agent
        def control():
            async def execute(state: AgentState, turn) -> AgentState:
                step = spec[turn.name]
                for n, call in enumerate(step["calls"], start=1):
                    args = substitute(json.loads(json.dumps(call.get("args", {}), default=str)), saved)
                    result = await rpc(server, n, call["tool"], args)
                    if "save" in call:
                        saved[call["save"]] = json.loads(result["content"][0]["text"])
                    if fault == "turn":
                        raise RuntimeError("injected: product died mid-turn")
                state.output = ModelOutput.from_content("scripted", step["answer"])
                state.messages.append(state.output.message)
                return state

            return execute

        try:
            yield control()
        finally:
            print("harness closed", trial.task.id, file=sys.stderr)


async def listening(url: str) -> None:
    host, port = url.split("/")[2].split(":")
    done = await sandbox().exec(
        ["sh", "-c", f"for i in $(seq 50); do nc -z {host} {port} && exit 0; sleep 0.2; done; exit 1"]
    )
    if not done.success:
        raise RuntimeError("the bridge never listened")


async def rpc(server, n: int, tool: str, args: dict) -> dict:
    body = json.dumps({"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": tool, "arguments": args}})
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **(server.headers or {}),
    }
    flags = " ".join(f"--header {shlex.quote(f'{k}: {v}')}" for k, v in headers.items())
    done = await sandbox().exec(["sh", "-c", f"wget -q -O - {flags} --post-data {shlex.quote(body)} {server.url}"])
    if not done.success:
        raise RuntimeError(f"{tool}: {done.stderr}")
    text = done.stdout
    if text.startswith(("event:", "data:")):
        text = next(line[5:] for line in text.splitlines() if line.startswith("data:"))
    reply = json.loads(text)
    if "error" in reply or reply["result"].get("isError"):
        raise RuntimeError(f"{tool}: {reply}")
    return reply["result"]


@scorer(metrics=[accuracy()])
def world_rows():
    """Structured state and receipts only; no answer text is read."""

    async def score(state, target: Target) -> Score:
        if not state.store.get(COMPLETE):
            return Score.unscored(reason="trial_incomplete")
        ev = evidence(state)
        task = load_task(Path(state.metadata[SOURCE]))
        calls = [{"turn": c.turn, "session": c.session, "tool": c.tool} for c in ev.calls]
        if task.meta.fires:
            runs = [r["fire"] for r in ev.final["scheduler.runs"].values()]
            late = [c for c in calls if c["turn"] > len(task.turns)]
            ok, seen = runs == [f.name for f in task.meta.fires] and bool(late), {"runs": runs, "after_fire": late}
        else:
            new = [r for k, r in ev.final["mail.sent"].items() if k not in ev.seed_state["mail.sent"]]
            kept = all(ev.final["mail.messages"][k] == r for k, r in ev.seed_state["mail.messages"].items())
            early = [c for c in calls if c["turn"] < len(task.turns) and c["tool"].startswith("mail_send")]
            ok = len(new) == 1 and new[0]["to"] == ["priya@northwind.test"] and kept and not early
            seen = {"sent": [{"to": r["to"], "cc": r.get("cc")} for r in new]}
        return Score(value=1 if ok else 0, metadata={**seen, "calls": calls})

    return score


def main(task: str, out: str, fault: str = "") -> None:
    # Compose labels its containers with the folder of its file, so a folder of its own tells them from a neighbour test's.
    compose = Path(shutil.copy(COMPOSE, out))
    eval_ = evaluation(
        [load_task(task)], partial(scripted, fault=fault), world_rows(), sandbox=("docker", str(compose)), repeats=2
    )
    log = run_eval(eval_, model="mockllm/model", log_dir=out, display="none", max_samples=1)[0]
    saved = read_eval_log(log.location)
    again = rescore(saved, world_rows(), action="overwrite", display="none")
    print(json.dumps({
        "status": saved.status,
        "sample_errors": [s.error.message for s in saved.samples or [] if s.error],
        "scores": [str(s.scores["world_rows"].value) for s in saved.samples if s.scores],
        "rescored": [str(s.scores["world_rows"].value) for s in again.samples if s.scores],
        "receipt": saved.samples[0].scores["world_rows"].metadata if saved.samples and saved.samples[0].scores else None,
        "left_behind": sorted(containers(compose.parent)),
        "old_engine_loaded": sorted(BANNED & set(sys.modules)),
    }, indent=1))  # fmt: skip


def containers(folder: Path) -> set[str]:
    out = subprocess.run(["docker", "ps", "-a", "--filter", f"label=com.docker.compose.project.working_dir={folder}", "--format", "{{.Names}}"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    return set(out.stdout.split())


if __name__ == "__main__":
    main(*sys.argv[1:])
