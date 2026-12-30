"""Parallax tasks as native Inspect AI evals.

Inspect owns execution: samples, repeats, concurrency, sandboxes, limits, retries and the log. This module supplies
only what Inspect has no notion of: a seeded world exposed as tools, turns and timed events that move it, and the
world's own evidence, saved in the sample store so any scorer can read it back from a log.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import anyio
from inspect_ai import Epochs
from inspect_ai import Task as Eval
from inspect_ai.agent import Agent, AgentState, run
from inspect_ai.dataset import Sample
from inspect_ai.event import Event, ModelEvent
from inspect_ai.log import transcript
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool, ChatMessageUser, Model
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, ToolDef, ToolError, ToolParams
from inspect_ai.util import Limit, SandboxEnvironmentType, store, time_limit
from pydantic import JsonValue

from parallax.models import (
    ApprovalDecision,
    Capability,
    CommandCheck,
    Fire,
    JsonObject,
    RunOrigin,
    Step,
    StepKind,
    Task,
    TurnInput,
    WorldEvidence,
    WorldPatch,
)
from parallax.task import fire_patch, load_task, rebind_persona, run_date
from parallax.workspace import attach, seed_files, snapshot, snapshot_turns, verify
from parallax.world.core import World
from parallax.world.service import ToolSpec

logger = logging.getLogger(__name__)
# Harnesses namespace MCP tools as <prefix><server><sep><tool>; the world server is always "world".
_MCP_PREFIX = re.compile(r"^(?:mcp__world__|mcp_world_|world__|world\.|world/)")

EVIDENCE = "parallax:evidence"
REFUSED = "parallax:refused"  # each time a provider refused a model call: when, and how long before it was asked again
ENDED = "parallax:ended"
COMPLETE = "parallax:complete"  # absent when the trial faulted or was stopped: never a plain failure
TURNS = "parallax:turns"  # what was delivered and answered, turn by turn
FILES = "parallax:files"  # turn -> the workspace after it; "final" is how the trial left it
VERIFIED = "parallax:verified"  # command check id -> its outcome on the final files
RUN_DATE = "parallax:run_date"  # the date relative words like "tomorrow" are judged against
SOURCE = "parallax:task"
NOW = "parallax:now"  # when the trial started: its dates are counted from it, and a later grading reads the same ones
PRODUCT = "parallax:product"  # what the product reported about its own state, for the grading policies that read it
ACCOUNT = "parallax:account"  # the address the product signed in as, when it was not the seed's
APPROVALS = "parallax:approvals"  # the cards a product raised and their answers; absent when it reports none
PLAN = "parallax:plan"  # every planned task and its hash, in the log's header even when a trial leaves no sample
DEADLINE = "parallax:deadline_s"  # what each trial was given, in the log's header
LEFT_OUT = "parallax:left_out"  # selected tasks no side ran, and why
FIRE_TEXT = 'Scheduled task "{title}" is due now ({at}). Instructions you saved: {instruction}'


class Trial:
    """What a harness gets for one sample: the task as the user states it, and its seeded world."""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.limit: Limit | None = None  # the trial's own time, once its clock starts
        self._world: World | None = None

    def sign_in(self, email: str) -> None:
        """Make `email` the task's user, for a product that signs in an account of its own. Call it before the world."""
        if self._world is not None:
            raise RuntimeError("the world already knows its user by another address")
        self.task = rebind_persona(self.task, email)
        store().set(ACCOUNT, email)

    @property
    def remaining_s(self) -> float | None:
        """What is left of the trial's time, so a product can end its own turn first and keep what it had said."""
        return self.limit.remaining if self.limit is not None else None

    @property
    def world(self) -> World:
        if self._world is None:
            self._world = World.for_task(self.task)
        return self._world

    @property
    def tools(self) -> tuple[Tool, ...]:
        """The world's tools, for a harness inside Inspect. One outside it is served the world (`world.hosting`)."""
        return tuple(world_tool(self.world, spec) for spec in self.world.specs())


@dataclass(frozen=True)
class TurnContext:
    index: int
    name: str
    new_session: bool
    attachments: tuple[str, ...] = ()  # already in the sandbox, named relative to its workspace
    origin: RunOrigin = RunOrigin.MEMBER
    approval: ApprovalDecision | None = None  # the user's answer to every card this turn raises


# A harness opens its product for one sample and yields the Inspect agent that answers each turn. The agent's output is
# what the user was shown, and is the answer that is graded; what it wrote on the way there belongs in its messages.
Harness = Callable[[Trial], AbstractAsyncContextManager[Agent]]


def world_tool(world: World, spec: ToolSpec) -> Tool:
    async def execute(**args: object) -> str:
        ok, result = await world.call(spec.name, json.loads(json.dumps(args)))
        text = json.dumps(result, ensure_ascii=False)
        if not ok:
            raise ToolError(text)
        return text

    parameters = ToolParams.model_validate(spec.input_schema)
    for name, parameter in parameters.properties.items():
        parameter.description = parameter.description or name  # Inspect's own rule for MCP tools
    return ToolDef(
        execute,
        name=spec.name,
        description=spec.description,
        parameters=parameters,
        max_output=0,
    ).as_tool()


def sample(task: Task) -> Sample:
    if Capability.WORLD_CLOCK in task.meta.requires:
        raise ValueError(
            f"task {task.id} needs the seed's clock: agents run on the real one, so write its dates from {{now}}"
        )
    return Sample(
        id=task.id,
        input=task.turns[0].text,
        metadata={
            SOURCE: str(task.path),
            "task_hash": task.hash,
            "task_version": task.meta.version,
        },
        files=seed_files(task),
    )


def planned(state: TaskState) -> Task:
    """The task this trial ran, with the dates and the user it ran with."""
    task = load_task(Path(state.metadata[SOURCE]), datetime.fromisoformat(state.store.get(NOW)))
    if task.hash != state.metadata["task_hash"]:
        raise ValueError(f"task {task.id} changed on disk since this trial was planned")
    email = state.store.get(ACCOUNT)
    return rebind_persona(task, email) if email else task


def evidence(state: TaskState) -> WorldEvidence:
    return WorldEvidence.model_validate(state.store.get(EVIDENCE))


def fire_text(fire: Fire, job: JsonObject, tz: str) -> str:
    at = fire.at.astimezone(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M %Z")
    return FIRE_TEXT.format(title=job.get("title", ""), at=at, instruction=job.get("instruction", ""))


@solver
def scenario(harness: Harness, deadline_s: float | None) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        store().set(NOW, datetime.now(UTC).isoformat())  # its own: a long campaign crosses midnight
        task = planned(state)
        store().set(RUN_DATE, run_date(task))
        trial = Trial(task)
        try:
            # From here, not from the sample's start: waiting for the campaign's budget is not the agent's time.
            with time_limit(deadline_s) as trial.limit:
                async with harness(trial) as agent:
                    await converse(state, trial.task, trial.world, agent)
            store().set(COMPLETE, True)
        finally:
            store().set(ENDED, time.time())
            store().set(EVIDENCE, trial.world.evidence().model_dump(mode="json"))
            if Capability.WORKSPACE in task.meta.requires:
                # Shielded: a trial its limit stopped still shows what it had done.
                with anyio.CancelScope(shield=True):
                    await keep_files(task)
        return state

    return solve


def canonical_tool_name(name: str) -> str:
    return _MCP_PREFIX.sub("", name)


def steps(messages: Sequence[ChatMessage], turn: int) -> list[JsonValue]:
    """The agent's own account of a turn. It explains the world's record of what happened, and never replaces it."""
    results = {m.tool_call_id: m for m in messages if isinstance(m, ChatMessageTool)}
    found: list[Step] = []
    for message in messages:
        if not isinstance(message, ChatMessageAssistant):
            continue
        if message.text:
            found.append(Step(turn=turn, kind=StepKind.MESSAGE, output=message.text))
        for call in message.tool_calls or []:
            done = results.get(call.id)
            found.append(
                Step(
                    turn=turn,
                    kind=StepKind.TOOL_CALL,
                    name=canonical_tool_name(call.function),
                    args=call.arguments,
                    output=done.text if done else None,
                    ok=done.error is None if done else None,
                )
            )
    return [s.model_dump(mode="json") for s in found]


async def keep_files(task: Task) -> None:
    try:
        files = await snapshot()
    except Exception as exc:  # never hides the fault that ended the trial; the checks then lack their evidence
        logger.warning("%s: %s", task.id, exc)
        return
    store().set(FILES, {**store().get(FILES, {}), "final": files})
    commands = [c for c in task.checks.checks if isinstance(c, CommandCheck)]
    store().set(VERIFIED, {k: v.model_dump(mode="json") for k, v in (await verify(files, commands)).items()})


def cut_short(events: Sequence[Event]) -> list[ChatMessage]:
    """The calls a turn's model had made, and the results it had read, from the model events of an unfinished turn."""
    asked = [e for e in events if isinstance(e, ModelEvent)]
    called: list[ChatMessage] = [e.output.message for e in asked if e.output.choices and e.output.message.tool_calls]
    return [*called, *(m for e in asked for m in e.input if isinstance(m, ChatMessageTool))]


async def converse(state: TaskState, task: Task, world: World, agent: Agent) -> None:
    session = 1
    turns: list[JsonObject] = []

    async def deliver(turn: TurnContext, text: str) -> None:
        index = turn.index
        history = [] if index == 1 or turn.new_session else list(state.messages)
        given = TurnInput(
            index=index,
            text=text,
            new_session=turn.new_session,
            attachments=turn.attachments,
            origin=turn.origin,
            approval=turn.approval,
        )
        turns.append({"input": given.model_dump(mode="json"), "answer": "", "steps": []})
        store().set(TURNS, turns)  # recorded before the agent runs, so a turn cut short still shows it was asked
        before = len(transcript().events)
        try:
            result = await run(agent, AgentState(messages=[*history, ChatMessageUser(content=text)]), turn=turn)
        except BaseException:  # stopped by a limit or a fault, so the agent hands back nothing of what it did
            turns[-1]["steps"] = steps(cut_short(transcript().events[before:]), index)
            store().set(TURNS, turns)
            raise
        state.messages, state.output = result.messages, result.output
        seen = {m.id for m in history}
        new = [m for m in result.messages if m.id not in seen]
        turns[-1] |= {"answer": result.output.completion, "steps": steps(new, index)}
        store().set(TURNS, turns)
        if index in snapshot_turns(task):
            store().set(FILES, {**store().get(FILES, {}), str(index): await snapshot()})

    for turn in task.turns:
        session += turn.index > 1 and turn.new_session
        world.set_position(turn.index, session)
        if turn.patch is not None:
            world.apply_patch(turn.patch)
        attached = await attach(task, turn)
        text = "\n".join([turn.text.rstrip(), "", *(f"Attached: {a}" for a in attached)]) if attached else turn.text
        await deliver(TurnContext(turn.index, turn.name, turn.new_session, attached, turn.origin, turn.approval), text)
    for index, fire in enumerate(task.meta.fires, start=len(task.turns) + 1):
        session += 1
        world.set_position(index, session)
        if fire.patch is not None:
            world.apply_patch(fire_patch(task, fire.patch))
        if (job := world.fire(fire)) is None:
            continue
        row = {"id": f"run-{fire.name}", "job": str(job.get("id")), "at": fire.at.isoformat(), "fire": fire.name}
        world.apply_patch(WorldPatch(insert={"scheduler.runs": [row]}))
        await deliver(TurnContext(index, fire.name, True), fire_text(fire, job, task.world.user.timezone))


def evaluation(
    tasks: Sequence[Task],
    harness: Harness,
    scorer: Scorer,
    *,
    name: str = "scenario",
    version: int = 0,
    model: Model | None = None,
    sandbox: SandboxEnvironmentType | None = None,
    repeats: int = 1,
    deadline_s: float | None = None,
    left_out: Mapping[str, str] | None = None,
) -> Eval:
    return Eval(
        name=name,  # which side of a comparison this is
        version=version,
        model=model,
        metadata={PLAN: {t.id: t.hash for t in tasks}, DEADLINE: deadline_s, LEFT_OUT: dict(left_out or {})},
        dataset=[sample(t) for t in tasks],
        solver=scenario(harness, deadline_s),
        scorer=scorer,
        sandbox=sandbox,
        epochs=Epochs(repeats),
        # A fault never cancels the trials beside it, and leaves the log an error so `eval_set` retries that trial.
        fail_on_error=True,
        continue_on_fail=True,
    )
