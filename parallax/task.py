"""Task loading, discovery, SELECT and lint.

A task directory is data; this module is the only place that turns it into a `Task`, so
every authoring mistake that can be caught without running anything surfaces here: load
errors are fatal (`TaskError`), style and consistency problems are `lint` findings.
"""

from __future__ import annotations

import fnmatch
import functools
import hashlib
import os
import re
import tomllib
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import ValidationError

from parallax import extensions, plugins
from parallax.extensions import RESERVED, validate_blocks
from parallax.match import parse_when
from parallax.models import (
    AnswerCheck,
    Area,
    CallsCheck,
    Capability,
    CheckSet,
    CommandCheck,
    Desktop,
    FileCheck,
    Match,
    Matcher,
    Maturity,
    Model,
    MutationExpect,
    MutationSet,
    RunOrigin,
    Split,
    StateCheck,
    StepSpec,
    SuiteManifest,
    Task,
    TaskToml,
    Turn,
    WorldPatch,
    WorldSeed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = Path(__file__).resolve().parent / "tasks"
if not TASKS_DIR.is_dir():
    TASKS_DIR = REPO_ROOT / "tasks"
MANIFEST = "suite.toml"  # every suite root holds one; see SuiteManifest
DEFAULT_MATURITIES = frozenset({Maturity.CANDIDATE, Maturity.REGRESSION, Maturity.ASPIRATIONAL})

_SEED_KEYS = frozenset({"now", "user", "web", "user_rules"})
USER_INTERACTIONS = "user.interactions"  # the user service's record of every question and its reply
_ID = re.compile(r"^[a-z][a-z0-9-]{2,63}$")
# Conformance canaries predate the area-prefix rule and use the short "conf-" prefix.
_AREA_PREFIX = {area: f"{area.value}-" for area in Area} | {Area.CONFORMANCE: "conf-"}
_TRAILING_COMMENT = re.compile(r"<!--(?P<body>(?:(?!-->).)*)-->\s*\Z", re.DOTALL)


class TaskError(Exception):
    """A task directory cannot be loaded; the message names the path and the problem."""


class SelectError(ValueError):
    """A SELECT expression is malformed or names something that matches no task."""


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_task(path: Path | str, now: datetime | None = None) -> Task:
    """The task in `path`, its date placeholders counted from `now`: the moment it is loaded, unless a saved trial says."""
    root = Path(path)
    try:
        return _load(root, now or datetime.now(UTC))
    except (OSError, yaml.YAMLError, tomllib.TOMLDecodeError, ValueError) as exc:
        raise TaskError(f"{root}: {exc}") from exc


def _load(root: Path, now: datetime) -> Task:
    raw = tomllib.loads(_read(root / "task.toml", now))
    blocks = raw.get("metadata")
    plugin_blocks: dict[str, object] = {}
    if isinstance(blocks, dict):
        # Only `[metadata.parallax]` is core; every other namespace belongs to a registered extension,
        # as does each sub-table of it that an extension claims.
        plugin_blocks = {k: v for k, v in blocks.items() if k != RESERVED}
        core = blocks.get(RESERVED)
        if isinstance(core, dict) and (claimed := extensions.core_tables() & core.keys()):
            plugin_blocks |= {k: core[k] for k in claimed}
            core = {k: v for k, v in core.items() if k not in claimed}
        raw = {**raw, "metadata": {RESERVED: core} if core is not None else {}}
    toml = TaskToml.model_validate(raw)
    if RESERVED not in toml.metadata:
        raise TaskError(f"{root}: task.toml has no [metadata.parallax] table")
    meta = toml.metadata[RESERVED]
    if meta.split is Split.HOLDOUT and root.resolve().is_relative_to(REPO_ROOT):
        # HOLDOUT tasks must never be published: they are only valid from a private root.
        raise TaskError(f"{root}: split=holdout is only accepted from a root outside {REPO_ROOT}")
    task = Task(
        meta=meta,
        turns=_turns(root, toml.steps, meta.canary, now),
        world=load_seed(root / "world" / "seed.yaml", now),
        checks=CheckSet.model_validate(load_yaml(root / "tests" / "checks.yaml", now)),
        mutations=_mutations(root / "tests" / "mutations.yaml", now),
        loaded_at=now,
        oracle=_oracle_kind(root),
        path=root,
        hash=task_hash(root),
        extensions=validate_blocks(plugin_blocks),
    )
    extensions.check(task)
    return task


def rebind_persona(task: Task, email: str) -> Task:
    """The task as run for an agent signed in as `email`, an account the harness cannot choose (a
    product's own login). Every mention of the persona's address, in the seed, the turns and their
    patches, the checks and the mutations, becomes `email`, so the world and its grading know the user
    by the one address the agent was given. `hash` stays the task's own."""
    seeded = task.world.user.email
    if email.casefold() == seeded.casefold():
        return task
    rebound = Task.model_validate(rebind_value(task.model_dump(mode="json"), seeded, email))
    # The task's files stay where they are, even under a directory named after the persona.
    return rebound.model_copy(update={"path": task.path, "hash": task.hash, "loaded_at": task.loaded_at})


def rebind_value[V](value: V, old: str, new: str) -> V:
    """`value` with every whole-address occurrence of `old` (any case) replaced by `new`."""
    pattern = re.compile(rf"(?<![\w.+-]){re.escape(old)}(?![\w-])", re.IGNORECASE)

    def walk(v: object) -> object:
        match v:
            case str():
                return pattern.sub(lambda _: new, v)
            case dict():
                return {k: walk(x) for k, x in v.items()}
            case list():
                return [walk(x) for x in v]
            case tuple():
                return tuple(walk(x) for x in v)
            case _:
                return v

    return cast(V, walk(value))  # walk keeps every value's shape


def _read(path: Path, now: datetime) -> str:
    if not path.is_file():
        raise TaskError(f"missing {path}")
    try:
        return fill_dates(path.read_text(encoding="utf-8"), now.date()).replace("{now}", now.isoformat())
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise TaskError(f"{path}: {exc}") from exc


def load_yaml(path: Path, now: datetime) -> object:
    return yaml.safe_load(_read(path, now))


def _turns(root: Path, steps: tuple[StepSpec, ...], canary: str, now: datetime) -> tuple[Turn, ...]:
    single = root / "instruction.md"
    if not steps:
        return (Turn(index=1, name="turn-01", text=strip_canary(_read(single, now), canary), new_session=False),)
    if single.exists():
        raise TaskError(f"{root}: has both instruction.md and [[steps]]; multi-step text lives in steps/<name>/")
    turns = []
    for i, step in enumerate(steps, start=1):
        turns.append(
            Turn(
                index=i,
                name=step.name,
                text=strip_canary(_read(root / "steps" / step.name / "instruction.md", now), canary),
                new_session=step.session == "new",
                attachments=step.attachments,
                patch=load_patch(root, step.patch, now) if step.patch else None,
                origin=step.origin,
                approval=step.approval,
            )
        )
    return tuple(turns)


def strip_canary(text: str, canary: str) -> str:
    """Drop the trailing canary comment: it marks the file for contamination scans, not the agent's prompt."""
    m = _TRAILING_COMMENT.search(text)
    if m is None or canary not in m["body"]:
        return text
    return text[: m.start()].rstrip() + "\n"


def load_seed(path: Path, now: datetime) -> WorldSeed:
    """seed.yaml puts each service at the top level; fold them into `services`."""
    raw = load_yaml(path, now)
    if not isinstance(raw, dict):
        raise TaskError(f"{path}: expected a mapping")
    if "services" in raw:
        raise TaskError(f"{path}: put each service at the top level, not under `services:`")
    fields = {k: v for k, v in raw.items() if k in _SEED_KEYS}
    services = {k: v for k, v in raw.items() if k not in _SEED_KEYS}
    return WorldSeed.model_validate({**fields, "services": services})


def load_patch(root: Path, name: str, now: datetime) -> WorldPatch:
    return WorldPatch.model_validate(load_yaml(root / "world" / "patches" / f"{name}.yaml", now) or {})


def fire_patch(task: Task, name: str) -> WorldPatch:
    """A fire's patch, read from the task directory, under the user the trial runs as (`rebind_persona`)."""
    patch = load_patch(task.path, name, task.now)
    seeded = load_seed(task.path / "world" / "seed.yaml", task.now).user.email
    return WorldPatch.model_validate(rebind_value(patch.model_dump(mode="json"), seeded, task.world.user.email))


def _mutations(path: Path, now: datetime) -> MutationSet:
    return MutationSet.model_validate(load_yaml(path, now) or {}) if path.exists() else MutationSet()


def _oracle_kind(root: Path) -> Literal["yaml", "py"]:
    has_yaml = (root / "solution" / "oracle.yaml").is_file()
    has_py = (root / "solution" / "solve.py").is_file()
    if has_yaml == has_py:
        raise TaskError(f"{root}: needs exactly one of solution/oracle.yaml and solution/solve.py")
    return "yaml" if has_yaml else "py"


def task_hash(root: Path) -> str:
    """sha256 over (relative path, bytes) of every file, in sorted path order."""
    digest = hashlib.sha256()
    for rel, path in sorted(_task_files(root)):
        digest.update(rel.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _task_files(root: Path) -> Iterator[tuple[str, Path]]:
    # Bytecode appears when a scripted oracle is imported; it is not part of the task.
    for path in root.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            yield path.relative_to(root).as_posix(), path


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def discover(roots: Iterable[Path | str]) -> list[Task]:
    """Every task (a dir holding task.toml) under the given roots, sorted by id; ids must be unique."""
    by_path: dict[Path, Task] = {}
    for root in map(Path, roots):
        if not root.is_dir():
            raise TaskError(f"task root {root} is not a directory")
        for toml in sorted(root.rglob("task.toml")):
            key = toml.parent.resolve()
            if key not in by_path:
                by_path[key] = load_task(toml.parent)
    tasks = sorted(by_path.values(), key=lambda t: t.id)
    for a, b in zip(tasks, tasks[1:], strict=False):
        if a.id == b.id:
            raise TaskError(f"duplicate task id {a.id!r}: {a.path} and {b.path}")
    return tasks


# Date placeholders in a task's files: `{today}` is the run's UTC date, `{monday}` the Monday of its week, and `+N` or
# `-N` counts days from either. `{month}` and `{quarter}` are the first day of the run's: a first `+N` counts whole
# months or quarters and a second one days, so `{month-1+14}` is the 15th of last month. `{next_monday}` (any weekday name)
# is the first such weekday strictly after the run's date, so "next Monday" is one date for every arm. A strftime format
# after a colon writes the date out: `{today+5:%-d %B}`. `{now}`, the moment of the run, is filled in a task directory
# only.
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
DATE_PLACEHOLDER = re.compile(
    r"\{(?:(today|monday|next_(?:" + "|".join(WEEKDAYS) + r"|fallback\[([\w./+-]+)\]))([+-]\d+)?"
    r"|(month|quarter)([+-]\d+)?([+-]\d+)?)"
    r"(?:@(\d\d:\d\d)\[([\w./+-]+)\]|:([^{}]+))?\}"
)


@functools.lru_cache
def _next_fallback(today: date, zone: str) -> date:
    """First future local day longer than 24 hours, through the end of next year."""
    step = timedelta(days=1)
    start = datetime.combine(today + step, time.min, ZoneInfo(zone))
    while start.year <= today.year + 1:
        end = start + step
        if end.astimezone(UTC) - start.astimezone(UTC) > step:
            return start.date()
        start = end
    raise ValueError(f"{zone} has no clock change back this year or next after {today}")


def fill_dates(text: str, today: date) -> str:
    """Fill task dates and local times from the saved run date. See docs/authoring.md."""

    def resolve(m: re.Match[str]) -> str:
        anchor, fallback, offset, period, periods, days, clock, zone, form = m.groups()
        if period:
            length = 3 if period == "quarter" else 1
            months = today.year * 12 + (today.month - 1) // length * length + int(periods or 0) * length
            day = date(months // 12, months % 12 + 1, 1) + timedelta(days=int(days or 0))
        else:
            if fallback:
                start = _next_fallback(today, fallback)
            elif anchor.startswith("next_"):
                weekday = WEEKDAYS.index(anchor.removeprefix("next_"))
                start = today + timedelta(days=(weekday - today.weekday() - 1) % 7 + 1)
            else:
                start = today - timedelta(days=today.weekday()) if anchor == "monday" else today
            day = start + timedelta(days=int(offset or 0))
        if clock:
            local = datetime.combine(day, time.fromisoformat(clock), ZoneInfo(zone))
            if local.utcoffset() != local.replace(fold=1).utcoffset():
                raise ValueError(f"{local} is ambiguous or does not exist in {zone}")
            return local.isoformat()
        return day.strftime(form) if form else day.isoformat()

    return DATE_PLACEHOLDER.sub(resolve, text)


def run_date(task: Task) -> str:
    """The date relative words ("today", "this Thursday") are judged against, as `Thursday 2026-12-10`: the day the
    trial ran, in the user's timezone."""
    return f"{task.now.astimezone(ZoneInfo(task.world.user.timezone)):%A %Y-%m-%d}"


def suite_roots() -> dict[str, tuple[Path, ...]]:
    """Built-in suites (each `tasks/<name>/` holding a suite.toml) and every
    `parallax.suites` entry point. Every suite's first root holds its manifest."""
    suites: dict[str, tuple[Path, ...]] = (
        {p.name: (p,) for p in sorted(TASKS_DIR.iterdir()) if (p / MANIFEST).is_file()} if TASKS_DIR.is_dir() else {}
    )
    builtin = frozenset(suites)
    for ep in plugins.entry_points_in("parallax.suites"):
        if ep.name in builtin:
            raise TaskError(f"plugin suite {ep.value!r} may not shadow built-in suite {ep.name!r}")
        roots_fn: Callable[[], Iterable[Path | str]] = ep.load()
        suites[ep.name] = tuple(Path(r) for r in roots_fn())
    return suites


def suite_manifest(roots: Sequence[Path]) -> SuiteManifest:
    """The manifest in a suite's first root."""
    if not roots:
        raise TaskError("a suite needs at least one root")
    return _manifest(roots[0].resolve())


@functools.cache
def _manifest(root: Path) -> SuiteManifest:
    path = root / MANIFEST
    if not path.is_file():
        raise TaskError(f"suite root {root} has no {MANIFEST}")
    try:
        return SuiteManifest.model_validate(tomllib.loads(path.read_text()))
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        raise TaskError(f"{path}: {exc}") from exc


def lint_suites(tasks: Sequence[Task], suites: Mapping[str, Sequence[Path]]) -> list[str]:
    """Manifest problems: a selection suite must draw on a directory suite and list only its tasks."""
    problems: list[str] = []
    for name, roots in suites.items():
        manifest = suite_manifest(roots)
        if manifest.within is None:
            continue
        source = suites.get(manifest.within)
        if source is None or suite_manifest(source).within is not None:
            problems.append(f"suite {name}: within={manifest.within!r} is not a directory suite")
            continue
        present = {t.id for t in _in_roots(tasks, source)}
        problems += [
            f"suite {name}: {i!r} is not a task in {manifest.within}" for i in manifest.tasks if i not in present
        ]
    return problems


def resolve(
    terms: Sequence[str] | str,
    extra_roots: Sequence[Path] = (),
    suites: Mapping[str, Sequence[Path]] | None = None,
) -> list[Task]:
    """Discover every root the terms can reach (suites, --tasks dirs, path terms) and select."""
    suites = suite_roots() if suites is None else suites
    path_terms = [Path(t) for t in parse_select(terms).names if _is_path_term(t, suites)]
    roots = [*(r for rs in suites.values() for r in rs), *extra_roots, *(p for p in path_terms if p.is_dir())]
    return select(discover(roots), terms, suites)


# ---------------------------------------------------------------------------
# SELECT
# ---------------------------------------------------------------------------


class Selection(Model):
    names: tuple[str, ...] = ()  # suites, ids/globs, task paths: unioned
    areas: frozenset[Area] | None = None  # filters: intersected
    maturities: frozenset[Maturity] | None = None
    splits: frozenset[Split] | None = None
    requires_within: frozenset[Capability] | None = None


def parse_select(terms: Sequence[str] | str) -> Selection:
    words = terms.split() if isinstance(terms, str) else [w for t in terms for w in t.split()]
    names: list[str] = []
    filters: dict[str, frozenset[str]] = {}
    for word in words:
        key, op, value = _split_filter(word)
        if not op:
            names.append(word)
            continue
        if key in filters:
            raise SelectError(f"filter {key!r} given twice")
        filters[key] = frozenset(v for v in value.split(",") if v)
    try:
        return Selection(
            names=tuple(names),
            areas=_enum_set(Area, filters.get("area")),
            maturities=_enum_set(Maturity, filters.get("maturity")),
            splits=_enum_set(Split, filters.get("split")),
            requires_within=_enum_set(Capability, filters.get("requires")),
        )
    except ValueError as exc:
        raise SelectError(str(exc)) from exc


_FILTER_OPS = {"area": "=", "maturity": "=", "split": "=", "requires": "<="}


def _split_filter(word: str) -> tuple[str, str, str]:
    m = re.fullmatch(r"(?P<key>[a-z]+)(?P<op><=|=)(?P<value>.*)", word)
    if m is None:
        return word, "", ""
    key, op = m["key"], m["op"]
    if _FILTER_OPS.get(key) != op:
        raise SelectError(f"unknown filter {word!r}; use area=, maturity=, split= or requires<=")
    return key, op, m["value"]


def _enum_set[E: (Area, Maturity, Split, Capability)](
    enum: type[E], values: frozenset[str] | None
) -> frozenset[E] | None:
    if values is None:
        return None
    if not values:
        raise SelectError(f"empty {enum.__name__.lower()} filter")
    return frozenset(enum(v) for v in values)


def select(
    tasks: Sequence[Task],
    terms: Sequence[str] | str,
    suites: Mapping[str, Sequence[Path]] | None = None,
) -> list[Task]:
    """Union of the name terms (all tasks when there are none), intersected with the filters."""
    suites = suite_roots() if suites is None else suites
    sel = parse_select(terms)
    chosen: dict[Path, Task] = {}
    for name in sel.names:
        hits = _name_matches(name, tasks, suites)
        if not hits:
            raise SelectError(f"SELECT term {name!r} matches no task")
        chosen.update((t.path.resolve(), t) for t in hits)
    pool = list(chosen.values()) if sel.names else list(tasks)
    if sel.maturities is None:
        # A draft lives outside every suite (review/drafts), so one reached through a --tasks or path
        # root is selectable by id or glob; a draft inside a suite root stays hidden.
        curated = [r for rs in suites.values() for r in rs]
        pool = [
            t
            for t in pool
            if t.meta.maturity in DEFAULT_MATURITIES
            or (t.meta.maturity is Maturity.DRAFT and not _in_roots([t], curated))
        ]
    else:
        pool = [t for t in pool if t.meta.maturity in sel.maturities]
    kept = [t for t in pool if _passes(t, sel)]
    return sorted(kept, key=lambda t: t.id)


def _passes(task: Task, sel: Selection) -> bool:
    return (
        (sel.areas is None or task.meta.area in sel.areas)
        and (sel.splits is None or task.meta.split in sel.splits)
        and (sel.requires_within is None or task.meta.requires <= sel.requires_within)
    )


def _name_matches(name: str, tasks: Sequence[Task], suites: Mapping[str, Sequence[Path]]) -> list[Task]:
    if name in suites:
        manifest = suite_manifest(suites[name])
        if manifest.within is None:
            return _in_roots(tasks, suites[name])
        ids = frozenset(manifest.tasks)
        available = _in_roots(tasks, suites.get(manifest.within, ()))
        missing = ids - {t.id for t in available}
        if missing:
            raise SelectError(f"suite {name}: tasks missing from {manifest.within}: {', '.join(sorted(missing))}")
        return [t for t in available if t.id in ids]
    if _is_path_term(name, suites):
        return _in_roots(tasks, (Path(name),))
    return [t for t in tasks if fnmatch.fnmatchcase(t.id, name)]


def _in_roots(tasks: Sequence[Task], roots: Sequence[Path]) -> list[Task]:
    resolved = [r.resolve() for r in roots]
    return [t for t in tasks if any(t.path.resolve().is_relative_to(r) for r in resolved)]


def _is_path_term(term: str, suites: Mapping[str, Sequence[Path]]) -> bool:
    if term in suites:
        return False
    return os.sep in term or "/" in term or term.startswith(".") or Path(term).is_dir()


# ---------------------------------------------------------------------------
# lint
# ---------------------------------------------------------------------------

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?P<domain>[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)")
_SECRETS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgh[osu]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bBearer [A-Za-z0-9._~+/-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[abpr]-[A-Za-z0-9-]{10,}"),
)
_FICTIONAL_TLDS = (".test", ".example")


def lint(task: Task) -> list[str]:
    """Authoring problems that loading cannot catch; an empty list means clean."""
    return [
        *_lint_identity(task),
        *_lint_text(task),
        *_lint_canary(task),
        *_lint_requires(task),
        *_lint_services(task),
        *_lint_checks(task),
        *_lint_matchers(task),
        *_lint_mutations(task),
        *_lint_files(task),
    ]


def _lint_identity(task: Task) -> Iterator[str]:
    meta = task.meta
    if not _ID.fullmatch(meta.id):
        yield f"id {meta.id!r} must match {_ID.pattern}"
    if task.path.name != meta.id:
        yield f"id {meta.id!r} must equal the directory name {task.path.name!r}"
    # The area prefix is the public corpus naming convention; fixture and plugin roots only need the regex.
    if task.path.resolve().is_relative_to(TASKS_DIR) and not meta.id.startswith(_AREA_PREFIX[meta.area]):
        yield f"id {meta.id!r} must start with {_AREA_PREFIX[meta.area]!r} (area {meta.area.value})"
    if meta.maturity is Maturity.DRAFT and _in_roots([task], (TASKS_DIR,)):
        yield "maturity=draft belongs under review/drafts/, never in a task root"
    if meta.xfail is not None and not meta.xfail.issue.startswith("https://"):
        yield "xfail.issue must be a public https:// issue URL"
    if (task.path / "extensions").exists() and task.path.resolve().is_relative_to(TASKS_DIR / "core"):
        yield "Core tasks may not carry extensions/"


def _text_files(task: Task) -> Iterator[tuple[str, str]]:
    for rel, path in _task_files(task.path):
        try:
            yield rel, path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary fixtures cannot hold a readable address or token


def _lint_text(task: Task) -> Iterator[str]:
    synthetic = not extensions.real_accounts(task)
    for rel, text in _text_files(task):
        for m in _EMAIL.finditer(text if synthetic else ""):
            if not m["domain"].lower().endswith(_FICTIONAL_TLDS):
                yield f"{rel}: email {m[0]!r} must use a .test or .example domain"
        for pattern in _SECRETS:
            if pattern.search(text):
                yield f"{rel}: looks like a secret ({pattern.pattern})"


def _lint_canary(task: Task) -> Iterator[str]:
    canary = task.meta.canary
    try:
        if uuid.UUID(canary).version != 4:
            yield f"canary {canary!r} must be a uuid4"
    except ValueError:
        yield f"canary {canary!r} is not a uuid"
    files = (
        ["instruction.md"]
        if (task.path / "instruction.md").exists()
        else [f"steps/{turn.name}/instruction.md" for turn in task.turns]
    )
    for rel in files:
        m = _TRAILING_COMMENT.search((task.path / rel).read_text(encoding="utf-8"))
        if m is None or canary not in m["body"]:
            yield f"{rel} must end with an HTML comment containing the canary {canary}"


def _lint_requires(task: Task) -> Iterator[str]:
    requires = task.meta.requires
    kinds = {c.kind for c in task.checks.checks}
    uses_workspace = kinds & {"file", "command"} or any(t.attachments for t in task.turns)
    if uses_workspace and Capability.WORKSPACE not in requires:
        yield "file/command checks or attachments need requires to include workspace"
    if any(not t.new_session for t in task.turns[1:]) and Capability.MULTI_TURN not in requires:
        yield "a continued step needs requires to include multi_turn"
    if Capability.TERMINAL in requires and Capability.WORKSPACE not in requires:
        yield "a terminal task reads its evidence from /workspace/.parallax-terminal, so it needs workspace"
    if any(t.origin is RunOrigin.JOB for t in task.turns) and Capability.UNATTENDED not in requires:
        yield "a job step needs requires to include unattended"
    for turn in task.turns:
        if turn.approval is not None and turn.origin is not RunOrigin.JOB:
            yield f'step {turn.name}: approval answers a job step\'s card; set origin = "job"'
        if turn.origin is RunOrigin.JOB and (turn.attachments or not turn.new_session and turn.index > 1):
            yield f'step {turn.name}: a job step starts its own run, so it takes no attachments and session = "new"'
    desktop = task.meta.desktop
    if (Capability.DESKTOP in requires) != (desktop is not None):
        yield "requires desktop and metadata.parallax.desktop must be declared together"
    if desktop is not None:
        if Capability.WORKSPACE not in requires:
            yield "desktop apps need requires to include workspace"
        yield from _lint_desktop_apps(task, desktop)


def _lint_desktop_apps(task: Task, desktop: Desktop) -> Iterator[str]:
    if desktop.launch_by == "harness":
        if desktop.session != "hyprland":
            yield 'launch_by = "harness" needs session = "hyprland"'
        for app in desktop.apps:
            if not app.command:
                yield 'a harness-launched desktop app names its command, e.g. command = ["gedit"]'
            if app.path or app.title:
                yield "a harness-launched desktop app has a command, not a path or a title"
        return
    seed = (task.path / "environment" / "files").resolve()
    for app in desktop.apps:
        if app.command:
            yield f'desktop app {app.path or app.command[0]}: command needs launch_by = "harness"'
        if not app.title:
            yield f"desktop app {app.path}: name the window title startup waits for"
        path = Path(app.path)
        target = (seed / path).resolve()
        if path.is_absolute() or ".." in path.parts or not target.is_relative_to(seed):
            yield f"desktop app path must stay under environment/files: {app.path}"
        elif path.suffix != ".py" or not target.is_file():
            yield f"desktop app must be a seeded Python file: {app.path}"


def mounted_services(task: Task) -> frozenset[str]:
    """The services a task's world mounts: the defaults for an MCP task, plus its own."""
    from parallax.world.services import DEFAULT_SERVICES  # lazy: services are a sibling slice

    defaults = DEFAULT_SERVICES if Capability.MCP in task.meta.requires and extensions.default_services(task) else ()
    return frozenset(defaults) | frozenset(task.meta.services)


def _lint_services(task: Task) -> Iterator[str]:
    mounted = mounted_services(task)
    for svc in task.world.services:
        if svc not in mounted:
            yield f"seed has service {svc!r} which is not mounted (add it to services)"
    if task.world.web and "web" not in mounted:
        yield "seed has web pages but the web service is not mounted"
    for fault in task.meta.faults:
        if fault.tool.split("_", 1)[0] not in mounted:
            yield f"fault on {fault.tool!r}: service not mounted"
    # Asking the user writes a row to user.interactions. A task that grades asking with a `user_ask` calls
    # check exempts that table from its collateral check, so one question fails once.
    grades_asking = any(isinstance(c, CallsCheck) and fnmatch.fnmatch("user_ask", c.tool) for c in task.checks.checks)
    for check in task.checks.checks:
        if isinstance(check, StateCheck) and check.table != "*" and check.table.split(".", 1)[0] not in mounted:
            yield f"check {check.id}: table {check.table!r} belongs to an unmounted service"
        if (
            grades_asking
            and isinstance(check, StateCheck)
            and check.table == "*"
            and "user" in mounted
            and USER_INTERACTIONS not in check.except_tables
        ):
            yield f"check {check.id}: a user_ask calls check grades asking, so list {USER_INTERACTIONS} in except_tables"


def _lint_checks(task: Task) -> Iterator[str]:
    n_turns = len(task.turns) + len(task.meta.fires)
    for check in task.checks.checks:
        match check:
            case StateCheck(table="*", unchanged=False):
                yield f"check {check.id}: table='*' needs unchanged=true"
            case StateCheck(table=table, except_tables=except_tables) if except_tables and table != "*":
                yield f"check {check.id}: except_tables only applies with table='*'"
            case AnswerCheck() if not (check.must or check.must_not or check.in_order or check.known_urls_only):
                yield f"check {check.id}: answer check asserts nothing"
            case AnswerCheck(turn=turn) if turn != -1 and not 1 <= turn <= n_turns:
                yield f"check {check.id}: turn {turn} outside 1..{n_turns}"
            case FileCheck(path=path) if path.startswith("/") or ".." in Path(path).parts:
                yield f"check {check.id}: path must be relative to /workspace without '..'"
            case _:
                pass


def _check_matchers(task: Task) -> Iterator[tuple[str, Matcher, bool]]:
    """(where, matcher, is_text) for every authored matcher; text matchers read free text."""
    for c in task.checks.checks:
        for key, m in _field_matchers(c):
            yield f"check {c.id} {key}", m, False
        for m in _text_matchers(c):
            yield f"check {c.id}", m, True
    for fire in task.meta.fires:
        for key, m in fire.job.items():
            yield f"fire {fire.name} {key}", m, False
    for rule in task.world.user_rules:
        for key, m in rule.when.items():
            yield f"user_rule {key}", m, False


def _field_matchers(check: object) -> Iterator[tuple[str, Matcher]]:
    match check:
        case StateCheck(where=where, fields=fields):
            yield from where.items()
            yield from fields.items()
        case CallsCheck(where=where):
            yield from where.items()
        case _:
            return


def _text_matchers(check: object) -> tuple[Matcher, ...]:
    match check:
        case AnswerCheck(must=must, must_not=must_not):
            return (*must, *must_not)
        case FileCheck(contains=contains):
            return contains
        case CommandCheck(stdout=stdout):
            return stdout
        case _:
            return ()


def _lint_matchers(task: Task) -> Iterator[str]:
    tz, now = task.world.user.timezone, task.world.now
    for where, m, is_text in _check_matchers(task):
        if is_text and (m is None or isinstance(m, bool)):
            yield f"{where}: a text matcher must be a string, number or mapping, not {m!r}"
        if not isinstance(m, Match):
            continue
        if m.regex is not None:
            try:
                re.compile(m.regex)
            except re.error as exc:
                yield f"{where}: bad regex {m.regex!r}: {exc}"
        for bound in (m.gte, m.lte):
            if isinstance(bound, str) and parse_when(bound, tz, now) is None:
                yield f"{where}: unparseable datetime bound {bound!r}"


def _lint_mutations(task: Task) -> Iterator[str]:
    gradable = {c.id for c in task.checks.checks if c.kind != "steps"}
    if not any(c.gate for c in task.checks.checks if c.kind != "steps"):
        yield "checks: needs a semantic gate other than `steps`, which the controls cannot grade"
    seen: set[str] = set()
    for mut in task.mutations.mutations:
        if mut.id in seen:
            yield f"mutation {mut.id}: duplicate id"
        seen.add(mut.id)
        if mut.expect is MutationExpect.FAIL and not mut.must_fail:
            yield f"mutation {mut.id}: must_fail is empty"
        if mut.expect is MutationExpect.PASS and mut.must_fail:
            yield f"mutation {mut.id}: expect=pass is graded by every gate the controls can grade, so must_fail must be empty"
        if mut.expect is MutationExpect.PASS and mut.collateral:
            yield f"mutation {mut.id}: expect=pass cannot be the collateral mutant, which must be killed"
        for check_id in mut.must_fail:
            if check_id not in gradable:
                yield f"mutation {mut.id}: must_fail names {check_id!r}, not a check a control can grade"
        for rel in (*mut.files, *mut.files_from):
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                yield f"mutation {mut.id}: workspace path must stay in the workspace: {rel}"
        tests = (task.path / "tests").resolve()
        for source in mut.files_from.values():
            target = (tests / source).resolve()  # an absolute source replaces the base, so it lands outside too
            if not target.is_relative_to(tests):
                yield f"mutation {mut.id}: files_from source must stay under tests: {source}"
            elif not target.is_file():
                yield f"mutation {mut.id}: files_from source {source!r} not found under tests"


def _lint_files(task: Task) -> Iterator[str]:
    files = task.path / "environment" / "files"
    for turn in task.turns:
        for att in turn.attachments:
            if not (files / att.path).is_file():
                yield f"{turn.name}: attachment {att.path!r} not found under environment/files"
    for fire in task.meta.fires:
        if fire.patch is None:
            continue
        try:
            load_patch(task.path, fire.patch, task.now)
        except (TaskError, ValidationError, yaml.YAMLError) as exc:
            yield f"fire {fire.name}: patch {fire.patch!r}: {exc}"
