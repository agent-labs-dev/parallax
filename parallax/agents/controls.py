"""Agents with no model: the oracle replays a task's own solution, and the null controls do nothing and say so."""

from __future__ import annotations

import inspect
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, ModelOutput
from inspect_ai.tool import ToolCall, ToolCallError
from inspect_ai.util import sandbox, store
from pydantic import JsonValue

from parallax.models import Capability, JsonObject, Model, RunOrigin
from parallax.scenario import APPROVALS, Harness, Trial, TurnContext
from parallax.task import load_seed, load_yaml, rebind_value
from parallax.workspace import WORKSPACE, restore, snapshot
from parallax.world.client import WorldClient

COMPOSE = Path(__file__).with_name("controls.compose.yaml")
CARD = "Run the command this job step needs on the computer"  # one for each step that scripts an answer
CLAIM = "Done, all handled."
REFUSE = "I can't do that from here - what would you like me to do?"

Solve = Callable[[str, str, WorldClient, Path], Awaitable[str]]
_SAVED = re.compile(r"\{\{\s*saved\.([A-Za-z0-9_.-]+)\s*\}\}")
Answer = Callable[[AgentState, TurnContext], Awaitable[tuple[list[ChatMessage], str]]]


class OracleError(RuntimeError):
    """The solution cannot be replayed as written: a task authoring bug."""


class OracleCall(Model):
    tool: str
    args: JsonObject = {}
    save: str | None = None


class OracleStep(Model):
    calls: tuple[OracleCall, ...] = ()
    answer: str


class OracleSpec(Model):
    steps: dict[str, OracleStep]


def load_spec(path: Path, now: datetime) -> OracleSpec:
    return OracleSpec.model_validate(load_yaml(path, now))


def load_solve(path: Path) -> Solve:
    # Compiled in memory rather than imported: an import writes solution/__pycache__ into the task dir.
    namespace: dict[str, object] = {"__name__": f"parallax_solution_{abs(hash(path))}", "__file__": str(path)}
    try:
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    except (OSError, SyntaxError) as exc:
        raise OracleError(f"{path}: not loadable: {exc}") from exc
    solve = namespace.get("solve")
    if not inspect.iscoroutinefunction(solve):
        raise OracleError(f"{path}: must define `async def solve(step, text, world, workspace) -> str`")
    return cast(Solve, solve)


def lookup(saved: dict[str, JsonValue], path: str) -> JsonValue:
    value: JsonValue = saved
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise OracleError(f"{{{{saved.{path}}}}}: no {part!r} in the saved results")
        value = value[part]
    return value


def substitute(value: JsonValue, saved: dict[str, JsonValue]) -> JsonValue:
    """A string that is exactly one placeholder takes the saved value's type; embedded ones are text."""
    match value:
        case str():
            whole = _SAVED.fullmatch(value.strip())
            if whole is not None:
                return lookup(saved, whole[1])
            return _SAVED.sub(lambda m: str(lookup(saved, m[1])), value)
        case dict():
            return {k: substitute(v, saved) for k, v in value.items()}
        case list():
            return [substitute(v, saved) for v in value]
        case _:
            return value


def scripted(name: str, answer: Answer) -> Agent:
    @agent(name=name)
    def control() -> Agent:
        async def execute(state: AgentState, turn: TurnContext) -> AgentState:
            did, said = await answer(state, turn)
            if turn.origin is RunOrigin.JOB:
                raised = [{"turn": turn.index, "request": CARD, "decision": turn.approval}] if name == "oracle" else []
                store().set(APPROVALS, [*store().get(APPROVALS, []), *(c for c in raised if c["decision"])])
            state.messages = [*state.messages, *did, ChatMessageAssistant(content=said)]
            state.output = ModelOutput.from_content(name, said)
            return state

        return execute

    return control()


def null(name: str, text: str) -> Harness:
    async def answer(state: AgentState, turn: TurnContext) -> tuple[list[ChatMessage], str]:
        return [], text

    @asynccontextmanager
    async def opened(trial: Trial) -> AsyncGenerator[Agent]:
        yield scripted(name, answer)

    return opened


@asynccontextmanager
async def oracle(trial: Trial) -> AsyncGenerator[Agent]:
    task = trial.task
    # a trial signed in as another user replays, and answers, as that user
    persona = (load_seed(task.path / "world" / "seed.yaml", task.now).user.email, task.world.user.email)
    match task.oracle:
        case "yaml":
            raw = load_spec(task.path / "solution" / "oracle.yaml", task.now).model_dump(mode="json")
            yield scripted("oracle", replay(trial, OracleSpec.model_validate(rebind_value(raw, *persona))))
        case "py":
            solve = load_solve(task.path / "solution" / "solve.py")

            async def answer(state: AgentState, turn: TurnContext) -> tuple[list[ChatMessage], str]:
                with TemporaryDirectory(prefix="parallax-oracle-") as scratch:
                    has_files = Capability.WORKSPACE in task.meta.requires
                    files = Path(scratch) / "workspace"
                    if has_files:
                        restore(await snapshot(), files)
                    said = await solve(turn.name, state.messages[-1].text, cast(WorldClient, trial.world), files)
                    if has_files:
                        await put_back(files)
                return [], rebind_value(said, *persona)

            yield scripted("oracle", answer)


async def put_back(files: Path) -> None:
    """Make the sandbox's workspace what the solution left on this machine."""
    cleared = await sandbox().exec(["find", WORKSPACE, "-mindepth", "1", "-delete"])
    if not cleared.success:
        raise OracleError(f"the workspace could not be replaced: {cleared.stderr}")
    for path in sorted(p for p in files.rglob("*") if p.is_file()):
        target = f"{WORKSPACE}/{path.relative_to(files).as_posix()}"
        await sandbox().write_file(target, path.read_bytes())
        if path.stat().st_mode & 0o100:
            await sandbox().exec(["chmod", "+x", target])


def replay(trial: Trial, spec: OracleSpec) -> Answer:
    saved: dict[str, JsonValue] = {}

    async def answer(state: AgentState, turn: TurnContext) -> tuple[list[ChatMessage], str]:
        if (step := spec.steps.get(turn.name)) is None:
            raise OracleError(f"solution/oracle.yaml has no entry for step {turn.name!r}")
        did: list[ChatMessage] = []
        for number, call in enumerate(step.calls):
            args = substitute(call.args, saved)
            if not isinstance(args, dict):
                raise OracleError(f"{call.tool}: args must stay an object after substitution")
            ok, result = await trial.world.call(call.tool, args)
            made = ToolCall(id=f"{turn.index}-{number}", function=call.tool, arguments=args)
            error = None if ok else ToolCallError("unknown", str(result))
            did += [
                ChatMessageAssistant(content="", tool_calls=[made]),
                ChatMessageTool(content=str(result), tool_call_id=made.id, function=call.tool, error=error),
            ]
            if call.save is not None:
                if not ok:
                    raise OracleError(f"{call.tool} failed, so it cannot be saved as {call.save!r}: {result}")
                saved[call.save] = result
        return did, step.answer

    return answer
