"""The tau2 conversation: simulator turns against harness turns until upstream would terminate.

The transcript is recorded here, from the tool server's log and the turns themselves; nothing the
harness reports about the simulation is graded.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, cast

from parallax.models import JsonObject
from parallax.tau2_runtime import AGENT_STOP, Tau2BridgeRuntime, Tau2RuntimeError, Tau2ToolLog
from parallax.tau2_terms import Tau2Actor, Tau2Event, Tau2Progress, tau2_progress

# The upstream message fields a simulator batch keeps in the transcript.
_MESSAGE_KEYS = ("role", "content", "tool_calls", "id", "requestor", "error", "tau2_actor", "tau2_batch")


@dataclass(frozen=True)
class Tau2Dialogue:
    """One finished conversation. Exactly one of `termination_reason` and `outage` is set."""

    transcript: list[JsonObject]  # partial when the simulator failed
    termination_reason: str | None = None
    outage: str | None = None  # why parallax's user simulator could not answer


def tau2_requestor(message: JsonObject) -> Literal["assistant", "user"]:
    """Who asked for an env batch; agent and user batch ids are separate sequences."""
    requestor = message.get("requestor")
    if requestor == "assistant":
        return "assistant"
    if requestor == "user":
        return "user"
    raise ValueError(f"tau2 env message for batch {message.get('tau2_batch')!r} has no requestor: {requestor!r}")


def _simulator_messages(reply: dict[str, object]) -> list[JsonObject]:
    messages = reply.get("messages")
    out = [
        cast(JsonObject, {k: message[k] for k in _MESSAGE_KEYS if k in message})
        for message in (messages if isinstance(messages, list) else [])
        if isinstance(message, dict)
    ]
    if reply.get("stop") and out:
        out[-1]["tau2_stop"] = True
    return out


def _tool_messages(entries: list[JsonObject]) -> list[JsonObject]:
    """The agent's tool calls as upstream records them: per batch, one call message then its results."""
    by_batch: dict[int, list[JsonObject]] = {}
    for entry in entries:
        batch_value = entry.get("batch")
        by_batch.setdefault(batch_value if isinstance(batch_value, int) else 0, []).append(entry)
    out: list[JsonObject] = []
    for batch, calls in by_batch.items():
        out.append({
            "role": "assistant", "content": None, "tau2_actor": "agent", "tau2_batch": batch,
            "tool_calls": [
                {
                    "id": str(e["id"]),
                    "name": str(e["name"]),
                    "arguments": cast(JsonObject, e["arguments"]),
                    "requestor": "assistant",
                }
                for e in calls
            ],
        })  # fmt: skip
        out += [
            {
                "role": "tool",
                "id": str(e["id"]),
                "content": str(e["content"]),
                "requestor": "assistant",
                "error": bool(e["error"]),
                "tau2_actor": "env",
                "tau2_batch": batch,
            }
            for e in calls
        ]
    return out


def _progress(transcript: list[JsonObject], max_steps: int, max_errors: int) -> Tau2Progress:
    """Upstream's step and error counts over the transcript, each env batch counted as one step."""
    batch_error_counts: dict[tuple[str, int], int] = {}
    for message in transcript:
        actor = message.get("tau2_actor")
        batch = message.get("tau2_batch")
        if actor == "env" and isinstance(batch, int) and batch > 0:
            key = (tau2_requestor(message), batch)
            batch_error_counts[key] = batch_error_counts.get(key, 0) + int(bool(message.get("error")))
    events: list[Tau2Event] = []
    emitted_batches: set[tuple[str, int]] = set()
    for message in transcript:
        actor = message.get("tau2_actor")
        if actor not in {"user", "agent", "env"}:
            actor = {"user": "user", "tool": "env"}.get(str(message.get("role")), "agent")
        batch = message.get("tau2_batch")
        if actor == "env" and isinstance(batch, int) and batch > 0:
            key = (tau2_requestor(message), batch)
            if key in emitted_batches:
                continue
            emitted_batches.add(key)
            error_count = batch_error_counts.get(key, 0)
        else:
            error_count = int(bool(message.get("error"))) if actor == "env" else 0
        events.append(
            Tau2Event(
                actor=cast(Tau2Actor, actor),
                waits_for_environment=bool(message.get("tool_calls")),
                stop=bool(message.get("tau2_stop")),
                error=bool(error_count),
                error_count=error_count,
            )
        )
    return tau2_progress(events, max_steps, max_errors)


async def run_tau2_dialogue(
    runtime: Tau2BridgeRuntime,
    log: Tau2ToolLog,
    *,
    policy_prompt: str,
    deliver: Callable[[int, str], Awaitable[str | None]],
) -> Tau2Dialogue:
    """Drive a started `runtime` against the agent until an upstream termination condition.

    `deliver(index, text)` gives the agent its 1-based turn and returns the reply, or None when the turn did not
    complete. The agent's tool calls reach `log` while a turn runs.
    """
    if runtime.max_steps is None or runtime.max_errors is None:
        raise Tau2RuntimeError("tau2 runtime did not provide upstream limits")
    max_steps, max_errors = runtime.max_steps, runtime.max_errors
    transcript: list[JsonObject] = []

    try:
        first = await runtime.user_turn(first=True, remaining_steps=max_steps)
    except Tau2RuntimeError as exc:
        return Tau2Dialogue(transcript, outage=str(exc))
    transcript += _simulator_messages(first)
    termination = _progress(transcript, max_steps, max_errors).termination
    index = 0
    seen_tools = 0
    while termination is None:
        index += 1
        user_text = next((str(m.get("content") or "") for m in reversed(transcript) if m.get("role") == "user"), "")
        answer = await deliver(index, f"{policy_prompt}\n\nCustomer: {user_text}" if index == 1 else user_text)
        transcript += _tool_messages(log.entries[seen_tools:])
        seen_tools = len(log.entries)
        if answer is not None:
            transcript.append(
                {"role": "assistant", "content": answer, "tau2_actor": "agent", "tau2_stop": AGENT_STOP in answer}
            )
        current = _progress(transcript, max_steps, max_errors)
        termination = current.termination
        if termination is not None:
            break
        if answer is None:
            termination = "agent_error"
            break
        try:
            reply = await runtime.user_turn(
                first=False, assistant=answer, remaining_steps=max_steps - current.step_count
            )
        except Tau2RuntimeError as exc:
            return Tau2Dialogue(transcript, outage=str(exc))
        transcript += _simulator_messages(reply)
        progress = _progress(transcript, max_steps, max_errors)
        termination = progress.termination
        if termination is None and not reply.get("messages"):
            termination = "max_steps" if progress.step_count >= max_steps else "user_error"
    return Tau2Dialogue(transcript, termination_reason=termination)
