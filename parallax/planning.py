"""The static trial matrix: which trials a run has, in order, and which of them are not applicable.

Everything here follows from the tasks, each harness's `HarnessInfo` and the run's options. Nothing opens a box, a
connection or a budget, so a preview, the runner and an external tool read the same matrix. Versions, probes and
resume keys need the run itself (`runner`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, assert_never

from parallax.box import BoxKind, desktop_box
from parallax.models import Capability, HarnessInfo, HarnessKind, Isolation, Task
from parallax.results import safe_segment, trial_rel_dir

NO_NETWORK_NA = "network = no-network needs the agent in a docker box (docker isolation)"


@dataclass(frozen=True)
class DeclaredArm:
    """An arm known only by its declaration, before any version probe."""

    name: str
    info: HarnessInfo


@dataclass(frozen=True)
class Slot[A: DeclaredArm]:
    task: Task
    harness: A
    model: str | None
    repeat: int


class Planned(Protocol):
    @property
    def task(self) -> Task: ...

    @property
    def model(self) -> str | None: ...


def harness_isolation(info: HarnessInfo, run_isolation: Isolation) -> Isolation:
    """Controls always run on the host and remote-only harnesses remotely; the rest follow the run."""
    match info.isolation:
        case Isolation.HOST | Isolation.REMOTE:
            return info.isolation
        case Isolation.DOCKER:
            return run_isolation
        case _:
            assert_never(info.isolation)


def trial_capabilities(info: HarnessInfo, run_isolation: Isolation) -> frozenset[Capability]:
    """What a trial can rely on: the harness's capabilities, plus the world's clock where it holds.
    A docker box runs the harness under px-clock, and a control (always on the host) reads no clock.
    An agent run with `--isolation host` reads the machine's real date, and a remote product keeps
    its own clock, so neither has it unless the harness declares `world_clock`."""
    caps = info.capabilities
    # A control writes the desktop app's evidence itself; an agent needs the box's desktop session to reach it.
    if info.kind is not HarnessKind.CONTROL and not desktop_box(info, harness_isolation(info, run_isolation)):
        caps -= {Capability.DESKTOP}
    match harness_isolation(info, run_isolation):
        case Isolation.DOCKER:
            caps |= {Capability.WORLD_CLOCK}
        case Isolation.HOST if info.isolation is Isolation.HOST:
            caps |= {Capability.WORLD_CLOCK}
        case _:
            pass
    return caps


def not_applicable(task: Task, info: HarnessInfo, run_isolation: Isolation) -> str | None:
    """Why this harness cannot attempt this task, or None when it can."""
    missing = task.meta.requires - trial_capabilities(info, run_isolation)
    if missing:
        return f"requires {', '.join(sorted(c.value for c in missing))}"
    # Only a docker box confines the agent itself. A host agent has the machine's network, and a remote product's agent
    # runs in its own cloud with its server-side web tools, so confining its device box would not make the trial
    # no-network. A control replays evidence on the host and runs no agent, so there is no agent to confine.
    if (
        task.network == "no-network"
        and info.kind is not HarnessKind.CONTROL
        and harness_isolation(info, run_isolation) is not Isolation.DOCKER
    ):
        return NO_NETWORK_NA
    return None


def selected_tasks(tasks: Sequence[Task], *, include_xfail: bool) -> list[Task]:
    chosen = [t for t in tasks if include_xfail or t.meta.xfail is None]
    if not chosen:
        raise ValueError("no tasks to run (xfail tasks need --include-xfail)")
    return chosen


def models_for(info: HarnessInfo, models: Sequence[str | None]) -> tuple[str | None, ...]:
    match info.kind:
        case HarnessKind.CONTROL:
            # A model-driven control (a plugin's baseline agent) still needs a model to drive it.
            if not info.pins_model:
                return (None,)
        case HarnessKind.OPEN | HarnessKind.PRODUCT:
            pass
        case _:
            assert_never(info.kind)
    chosen = tuple(m for m in models if m is not None)
    if chosen:
        return chosen
    if info.pins_model:
        raise ValueError(f"harness {info.name} pins a model: pass --model")
    return (None,)


def matrix[A: DeclaredArm](
    tasks: Sequence[Task], harnesses: Sequence[A], models: Sequence[str | None], repeats: int
) -> list[Slot[A]]:
    """Every trial in harness, model, task and repeat order."""
    if repeats < 1:
        raise ValueError("--repeats must be positive")
    return [
        Slot(task, harness, model, repeat)
        for harness in harnesses
        for model in models_for(harness.info, models)
        for task in tasks
        for repeat in range(repeats)
    ]


def only_pairs[P: Planned](plans: Sequence[P], pairs: Sequence[tuple[str, str]]) -> list[P]:
    """The plans of the named (task id, model) pairs, in planned order; every plan when no pair is named. A pair
    that matches no plan is an error, so a typo never shrinks a run in silence."""
    if not pairs:
        return list(plans)
    wanted = set(pairs)
    missing = wanted - {(p.task.id, p.model) for p in plans}
    if missing:
        raise ValueError(f"--pair matches no planned trial: {', '.join(f'{t}={m}' for t, m in sorted(missing))}")
    return [p for p in plans if (p.task.id, p.model) in wanted]


@dataclass(frozen=True)
class HarnessPlan(DeclaredArm):
    version: str | None  # None: the version probe failed, see `unavailable`
    config_hash: str
    unavailable: str | None = None
    # A box kind whose probe failed while another succeeded: only that kind's trials are INVALID,
    # so an optional image (the desktop's is amd64-only) cannot void the rest of the run.
    unavailable_boxes: Mapping[BoxKind, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TrialPlan:
    task: Task
    harness: HarnessPlan
    model: str | None
    repeat: int
    key: str
    attempt: int = 0  # the physical attempt: 0 the first, then one more per retry or resume of an INVALID row

    @property
    def identity(self) -> tuple[str, str, str | None, int]:
        return self.task.id, self.harness.name, self.model, self.repeat

    @property
    def rel_dir(self) -> str:
        return trial_rel_dir(self.task.id, self.harness.name, self.model, self.repeat, self.attempt)

    @property
    def name(self) -> str:
        """Harness and budget identifier shared by every attempt."""
        return f"{self.task.id}.{self.harness.name}.{safe_segment(self.model)}.{self.repeat}"
