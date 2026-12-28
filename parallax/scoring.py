"""The judge panel as an Inspect scorer. It reads the saved sample alone, so a log can be graded again at any time.

The panel is the eval's `grader` model role: one model, or a list that must all agree.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    Content,
    ContentImage,
    ContentText,
    GenerateConfig,
    Model,
    ResponseSchema,
    model_roles,
)
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.util import JSONSchema, LimitExceededError
from pydantic import JsonValue

from parallax.judging import (
    FALLBACK_ATTEMPTS,
    FALLBACK_INSTRUCTIONS,
    FALLBACK_MAX_TOKENS,
    FALLBACK_SAMPLING,
    FALLBACK_TIMEOUT_S,
    REPLY_CORRECTION,
    VALIDITY_QUESTIONS,
    Decision,
    FallbackCall,
    FallbackError,
    Judgment,
    agreement,
    judge_request,
    parse_reply,
    state_sha,
)
from parallax.models import (
    CommandOutcome,
    Evidence,
    JsonObject,
    Step,
    StepsCheck,
    Task,
    TrajectoryStatus,
    TurnInput,
    Verdict,
)
from parallax.scenario import COMPLETE, EVIDENCE, FILES, PRODUCT, RUN_DATE, TURNS, VERIFIED, evidence, planned
from parallax.semantic import POLICY_VERSION, grade_evidence
from parallax.verdict import decide, score, trace_evidence, turn_finals
from parallax.workspace import restore, snapshot_turns

STOPPED = "The trial was stopped by its time, token or cost limit before the agent finished."


def panel() -> list[Model]:
    found = model_roles().get("grader")
    if not found:
        raise ValueError("the eval names no `grader` model role to judge with")
    return found if isinstance(found, list) else [found]


def catalog_name(model: Model) -> str:
    """The name the judge's limits and sampling are pinned under: OpenRouter's `vendor/model`."""
    return model.name if "/" in model.name else str(model)


def settings(model: Model) -> GenerateConfig:
    pinned = FALLBACK_SAMPLING.get(catalog_name(model), {})
    reasoning = pinned.get("reasoning")
    return GenerateConfig.model_validate(
        {
            "max_tokens": FALLBACK_MAX_TOKENS,
            "attempt_timeout": FALLBACK_TIMEOUT_S,
            "temperature": pinned.get("temperature"),
            "reasoning_effort": reasoning.get("effort") if isinstance(reasoning, dict) else None,
        }
    )


def reply_schema(questions: Mapping[str, str]) -> ResponseSchema:
    # Spelled out: Inspect drops `$ref` when it sends a schema, which would leave the reply's items unconstrained.
    item = JSONSchema(
        type="object",
        properties={
            "q": JSONSchema(type="string", enum=sorted(questions)),
            "why": JSONSchema(type="string"),  # before `yes`: fields are written in order, so the reason comes first
            "yes": JSONSchema(anyOf=[JSONSchema(type="boolean"), JSONSchema(type="null")]),
        },
        required=["q", "why", "yes"],
        additionalProperties=False,
    )
    schema = JSONSchema(
        type="object",
        properties={"items": JSONSchema(type="array", items=item)},
        required=["items"],
        additionalProperties=False,
    )
    return ResponseSchema(name="judgment", json_schema=schema, strict=True)


def judge_identity(models: list[Model]) -> str:
    """Everything that shapes a verdict. Scores under different identities answer different questions."""
    declared = {
        "instructions": FALLBACK_INSTRUCTIONS,
        "validity": VALIDITY_QUESTIONS,
        "correction": REPLY_CORRECTION,
        "attempts": FALLBACK_ATTEMPTS,
        "schema": reply_schema({}).model_dump(mode="json"),
        "panel": [
            {
                "model": str(m),
                "base_url": m.api.base_url,
                "routing": {k: v for k, v in m.model_args.items() if k == "provider"},
                "settings": m.config.merge(settings(m)).model_dump(mode="json", exclude_none=True),
            }
            for m in models
        ],
    }
    digest = hashlib.sha256(json.dumps(declared, sort_keys=True).encode()).hexdigest()
    return f"{POLICY_VERSION}:{digest[:16]}"


async def ask_one(
    model: Model, state: dict[str, JsonValue], questions: Mapping[str, str]
) -> tuple[dict[str, Decision], list[FallbackCall]]:
    text, images = judge_request(catalog_name(model), state, questions)
    content: list[Content] = [ContentText(text=text)]
    for image in images:
        content += [ContentText(text=image.reference), ContentImage(image=image.data_url)]
    messages: list[ChatMessage] = [ChatMessageSystem(content=FALLBACK_INSTRUCTIONS), ChatMessageUser(content=content)]
    config = settings(model).merge(GenerateConfig(response_schema=reply_schema(questions)))
    calls: list[FallbackCall] = []
    errors: list[str] = []
    for attempt in range(1, FALLBACK_ATTEMPTS + 1):
        started, output, failure, answered = time.monotonic(), None, None, None
        try:
            output = await model.generate(messages, config=config)
            answered = parse_reply(output.completion, questions)
        except LimitExceededError:
            raise  # the campaign's budget, never a judge's opinion
        except ValueError as exc:
            failure = f"{output.stop_reason if output else 'no reply'}: {exc}"
        except Exception as exc:  # a provider's failure, after Inspect's own retries, leaves the question undecided
            failure = f"{type(exc).__name__}: {exc}"
        usage = output.usage if output else None
        calls.append(
            FallbackCall(
                model=catalog_name(model),
                attempt=attempt,
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                cost_usd=usage.total_cost if usage else None,
                finish_reason=output.stop_reason if output else None,
                latency_ms=round((time.monotonic() - started) * 1000),
                error=failure,
            )
        )
        if answered is not None:
            return answered, calls
        errors.append(str(failure))
        if output is None:
            break
        messages = [
            *messages[:2],
            output.message,
            ChatMessageUser(content=REPLY_CORRECTION.format(error=failure)),
        ]
    raise FallbackError(f"{model}: " + " | ".join(errors), tuple(calls))


async def ask(state: dict[str, JsonValue], questions: Mapping[str, str], policy: str) -> Judgment:
    models, votes, errors, calls = panel(), [], [], []
    for model in models:
        try:
            reply, made = await ask_one(model, state, questions)
            votes.append((catalog_name(model), reply))
            calls += made
        except FallbackError as exc:
            errors.append(str(exc))
            calls += exc.calls
    return Judgment(
        policy=policy,
        identity=judge_identity(models),
        state_sha256=state_sha(state),
        questions=dict(questions),
        decisions=agreement(questions, votes, errors, len(models)),
        fallback_calls=tuple(calls),
        fallback_reason="; ".join(errors) or None,
    )


def record(state: TaskState, task: Task, scratch: Path) -> tuple[Evidence, dict[str, JsonValue]]:
    """The trial as the judge reads it: its evidence, its saved files put back under `scratch`, and how it ran."""
    turns: list[JsonObject] = state.store.get(TURNS, [])
    steps = [Step.model_validate(s) for t in turns for s in t["steps"]]  # ty: ignore[not-iterable]
    answers = tuple(str(t["answer"]) for t in turns)
    seeded = task.path / "environment" / "files"
    files = {turn: restore(archive, scratch / turn) for turn, archive in state.store.get(FILES, {}).items()}
    final = files.get("final")
    # nothing changed the files after the trial's last turn, so a turn it never reached reads the final ones
    after = {n: files.get(str(n), final) for n in snapshot_turns(task)}
    ev = Evidence(
        delivered_turns=tuple(TurnInput.model_validate(t["input"]) for t in turns),
        answers=answers,
        finals=turn_finals(answers, steps),
        world=evidence(state),
        workspace=final,
        turn_workspaces={n: root for n, root in after.items() if root is not None},
        seed_files=seeded if seeded.is_dir() else None,
        verify={k: CommandOutcome.model_validate(v) for k, v in state.store.get(VERIFIED, {}).items()},
        persona_tz=task.world.user.timezone,
    )
    done = bool(state.store.get(COMPLETE))
    execution: dict[str, JsonValue] = {
        "status": (TrajectoryStatus.COMPLETED if done else TrajectoryStatus.TIMEOUT).value,
        "error": None if done else STOPPED,
        "run_date": state.store.get(RUN_DATE),
        # An agent that reported no tool step at all may simply not report them, so its trace is left out, not empty.
        **trace_evidence(steps, {"no_tool_trace": not any(s.kind == "tool_call" for s in steps)}),
    }
    return ev, execution


def without_steps(task: Task) -> Task:
    """The task as a control is graded: a control has no product, so it has no steps for a `steps` check to read."""
    kept = tuple(c for c in task.checks.checks if not isinstance(c, StepsCheck))
    return task.model_copy(update={"checks": task.checks.model_copy(update={"checks": kept})})


@scorer(metrics=[accuracy(), stderr()])
def judged(steps: bool = True) -> Scorer:
    """Pass or fail from the judge panel, or unscored when the trial or the judges cannot support a verdict."""

    async def grade(state: TaskState, target: Target) -> Score:
        if state.store.get(EVIDENCE) is None:
            return Score.unscored(reason="no_evidence", explanation="the trial left no world evidence")
        task = planned(state) if steps else without_steps(planned(state))
        with TemporaryDirectory(prefix="parallax-files-") as scratch:
            ev, execution = record(state, task, Path(scratch))
            graded = await grade_evidence(
                task, ev, ask, str(state.model), execution=execution, product=state.store.get(PRODUCT)
            )
        status = TrajectoryStatus(str(execution["status"]))
        verdict, why = decide(None, (), status, graded.checks, execution_valid=graded.execution_valid)
        metadata = {
            "judge_identity": judge_identity(panel()),
            "score": score(graded.checks),
            "same_family": graded.same_family,
            "checks": [c.model_dump(mode="json") for c in graded.checks],
            "judgments": [j.model_dump(mode="json") for j in graded.judgments],
        }
        if verdict is Verdict.INVALID:
            return Score.unscored(reason="invalid", explanation=why, metadata=metadata)
        return Score(value=1 if verdict is Verdict.PASS else 0, metadata=metadata)

    return grade
