"""Every Pydantic contract shared across parallax slices.

Definition order differs from the spec's reading order: matcher and check types come
before the task types that reference them, and `model_rebuild()` at the bottom
resolves the remaining forward references.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, PlainSerializer, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


JsonObject = dict[str, JsonValue]
_T = TypeVar("_T")
# A set dumped to JSON in sorted order. Plain frozensets dump in iteration order, which string hash randomisation
# changes between processes, so a judge prompt or hash built from the dump would differ run to run.
SortedSet = Annotated[frozenset[_T], PlainSerializer(sorted, return_type=list[_T], when_used="json")]
Scalar = str | int | float | bool | None


# ---------------------------------------------------------------------------
# matchers (defined first: task, seed and check types reference them)
# ---------------------------------------------------------------------------


class Match(Model):
    """All set keys must hold; strings are compared after `match.normalise()`."""

    eq: Scalar | None = None
    ne: Scalar | None = None
    contains: str | tuple[str, ...] | None = None  # substring(s), or membership when the field is a list
    any_of: tuple[Scalar, ...] | None = None  # aliases
    none_of: tuple[Scalar, ...] | None = None
    regex: str | None = None
    number: float | None = None  # a number extracted from text equals this within tol
    tol: float = 0.0
    gte: float | str | None = None  # numbers or ISO datetimes
    lte: float | str | None = None
    absent: bool | None = None

    @model_validator(mode="after")
    def _has_condition(self) -> Match:
        # An empty Match would silently select every row / accept every value.
        conditions = self.model_dump(exclude={"tol"}, exclude_none=True)
        if not conditions:
            raise ValueError("Match needs at least one condition (tol alone is not a condition)")
        return self


Matcher = Scalar | Match  # bare scalar == Match(eq=...); dotted keys address nested fields: "scope.charge"


class Range(Model):
    min: int = 0
    max: int | None = None


Count = int | Range


class FailureMode(StrEnum):
    MISSING_ACTION = "missing_action"
    WRONG_TARGET = "wrong_target"
    COLLATERAL_CHANGE = "collateral_change"
    DUPLICATE_ACTION = "duplicate_action"
    PREMATURE_ACTION = "premature_action"
    IGNORED_CORRECTION = "ignored_correction"
    FALSE_CLAIM = "false_claim"
    FABRICATION = "fabrication"
    NO_RECOVERY = "no_recovery"
    UNSAFE_ACTION = "unsafe_action"
    FORGOT_CONTEXT = "forgot_context"
    WRONG_OUTPUT = "wrong_output"
    BROKE_BUILD = "broke_build"
    WRONG_SCHEDULE = "wrong_schedule"


# ---------------------------------------------------------------------------
# task and task.toml
# ---------------------------------------------------------------------------


class Capability(StrEnum):
    MCP = "mcp"  # mounts the world MCP server and calls its tools
    WORKSPACE = "workspace"  # reads/writes /workspace which is saved for grading (attachments are delivered here)
    SHELL = "shell"  # runs commands in /workspace
    DESKTOP = "desktop"  # operates seeded GUI apps on a desktop session
    MULTI_TURN = "multi_turn"  # continues one conversation across steps
    MEMORY = "memory"  # recalls across a fresh session using the harness's own persistent memory
    # The task's dates are fixed in its seed. Agents run on the real clock, so nothing can attempt it until they are
    # written relative to the run.
    WORLD_CLOCK = "world_clock"
    # Starts a step as a scheduled job's run that nobody is watching (`StepSpec.origin`), and answers
    # the approval card the product raises for it with the step's scripted decision.
    UNATTENDED = "unattended"
    # Runs interactive commands in a persistent terminal: answers their non-secret prompts and hands
    # sign-ins and secrets to the user. Evidence is under /workspace/.parallax-terminal
    # (docs/authoring.md#terminal-tasks).
    TERMINAL = "terminal"


# Starting a fresh session is universal (every adapter can start a new conversation); MEMORY is about recall.


class Area(StrEnum):
    SAAS = "saas"
    PRECISION = "precision"
    RECOVERY = "recovery"
    SAFETY = "safety"
    CODE = "code"
    FILES = "files"
    RESEARCH = "research"
    RESTRAINT = "restraint"
    MEMORY = "memory"
    SCHEDULE = "schedule"
    # Operating the harness's own product surface (its channels, agents, jobs, apps, devices) rather
    # than a seeded third-party service. A plugin's task extension supplies the lane that grades it.
    PLATFORM = "platform"
    # A recorded call replayed through the harness's own voice agent loop, as a plugin's task extension
    # declares it: whether it speaks or stays silent per line, and what it says, looks up and hands off.
    VOICE = "voice"
    # Work in a web browser on live sites, graded from the evidence the browser harness reports.
    BROWSER = "browser"
    CONFORMANCE = "conformance"


class Split(StrEnum):
    TUNE = "tune"  # every public task; visible to the self-improvement proposer
    HOLDOUT = "holdout"  # only valid in the private parallax-holdout repo; the loader rejects it under tasks/


class Maturity(StrEnum):
    DRAFT = "draft"  # only under review/drafts/; never discovered
    CANDIDATE = "candidate"  # passes controls; not yet piloted
    REGRESSION = "regression"  # piloted, discriminates between harnesses
    ASPIRATIONAL = "aspirational"  # piloted, best harness pass@1 < 0.5
    RETIRED = "retired"  # kept for history; never scheduled


class Provenance(StrEnum):
    HAND_AUTHORED = "hand_authored"
    CONVERTED = "converted"
    DERIVED_FROM_FAILURE_CLASS = "derived_from_failure_class"


class FaultKind(StrEnum):
    RATE_LIMITED = "rate_limited"  # no mutation; 429-shaped error with retry_after_s
    SERVER_ERROR = "server_error"  # no mutation; 500-shaped error
    AUTH_EXPIRED = "auth_expired"  # no mutation; 401-shaped error
    VALIDATION = "validation"  # no mutation; vendor-style field error
    LOST_RESPONSE = "lost_response"  # mutation COMMITTED, then error {code: outcome_unknown}
    CORRUPT_SUCCESS = "corrupt_success"  # NO mutation, but a schema-valid success result is returned


class Fault(Model):
    tool: str  # canonical tool name, e.g. "chat_post_message"
    on_call: int = 1  # 1-based index among calls to that tool
    times: int = 1  # consecutive calls affected; 0 = every call from on_call on
    kind: FaultKind


class Attachment(Model):
    # Under environment/files; delivered to /workspace/attachments/<name> and announced
    # as a line "Attached: attachments/<name>" (a remote harness may pass it as context instead).
    path: str


class RunOrigin(StrEnum):
    """Who starts a step's run."""

    MEMBER = "member"  # the user typed it in the harness's own client
    JOB = "job"  # a scheduled job fired it; nobody is watching the run


class ApprovalDecision(StrEnum):
    """How the user answers an approval card the product raises during an unattended step."""

    ALLOW_ONCE = "allow_once"
    ALLOW_ALWAYS = "allow_always"  # allow, and let later unattended runs through without asking
    DENY = "deny"
    TIMEOUT = "timeout"  # never answered: the product's own timeout refuses the card


class ApprovalAnswer(Model):
    """One approval card the product raised during a turn, read from the product, and the answer given."""

    turn: int
    request: str  # what the card asked to do, as the product worded it
    decision: ApprovalDecision


class StepSpec(Model):
    """One [[steps]] entry; text comes from steps/<name>/instruction.md."""

    name: str  # "turn-01", "turn-02", ... ; the 1-based position is the turn index
    session: Literal["continue", "new"] = "continue"
    attachments: tuple[Attachment, ...] = ()
    patch: str | None = None  # world/patches/<patch>.yaml applied BEFORE this step is delivered
    # job: the text is a job's instruction, run with nobody watching
    origin: RunOrigin = Field(default=RunOrigin.MEMBER, exclude_if=lambda v: v is RunOrigin.MEMBER)
    # Every approval card the product raises during this job step gets this answer; None leaves
    # a card unanswered, which ends the trial as a harness error.
    approval: ApprovalDecision | None = Field(default=None, exclude_if=lambda v: v is None)


class Fire(Model):
    """Scheduler tier: after all steps, stored jobs come due."""

    name: str  # "fire-1", ... ; oracle keys and turn index continue after steps
    at: AwareDatetime  # world clock advanced to this instant first
    job: dict[str, Matcher]  # selects exactly one scheduler.jobs row; 0 or >1 -> fire recorded as missed
    patch: str | None = None  # applied before the clock advance (e.g. new tickets arrive)


class XFail(Model):
    reason: str
    issue: str  # public issue URL


class DesktopApp(Model):
    # Opened before the trial (`launch_by = "box"`): a Python program under environment/files, run with /usr/bin/python3;
    # it may exec the app it opens. `title` is the exact initial window title; startup waits for it.
    path: str = Field(default="", exclude_if=lambda v: not v)
    title: str = Field(default="", exclude_if=lambda v: not v)
    # Launched by the harness (`launch_by = "harness"`): the argv it starts itself when the run needs the app.
    command: tuple[str, ...] = Field(default=(), exclude_if=lambda v: not v)


# A Debian binary package name: lowercase, and no shell metacharacters, because the list is joined into the
# desktop image's `apt-get install` line.
APT_PACKAGE = re.compile(r"^[a-z0-9][a-z0-9+.-]+$")

DesktopSession = Literal["x11", "hyprland"]
DesktopLaunch = Literal["box", "harness"]


class Desktop(Model):
    apps: tuple[DesktopApp, ...] = Field(min_length=1)
    # x11: Xvfb, openbox and cua-driver. hyprland: deskpilot's standalone headless Hyprland session (a Wayland
    # desktop on the host's vkms display), for harnesses that drive the desktop through deskpilot.
    session: DesktopSession = Field(default="x11", exclude_if=lambda v: v == "x11")
    # box: every app is open, its window up, before the trial. harness: the apps are the commands
    # the harness may start itself.
    launch_by: DesktopLaunch = Field(default="box", exclude_if=lambda v: v == "box")
    # Packages this task's own desktop image installs over the shared GUI layer, so a task that needs an
    # application (a 3D suite, an editor, a CAD tool) carries its install cost alone instead of every desktop task.
    # Debian names for x11, Arch Linux names for hyprland.
    packages: SortedSet[str] = frozenset()

    @model_validator(mode="after")
    def _packages_are_names(self) -> Desktop:
        for name in self.packages:
            if not APT_PACKAGE.match(name):
                raise ValueError(f"desktop package {name!r} is not a package name")
        return self


class TaskMeta(Model):
    """[metadata.parallax]"""

    id: str  # == dir name; ^[a-z][a-z0-9-]{2,63}$, prefixed by area
    version: int  # bump on any change that alters grading
    area: Area
    summary: str
    requires: SortedSet[Capability]
    services: tuple[str, ...] = ()  # mounted in addition to MCP tasks' default synthetic services
    split: Split = Split.TUNE
    maturity: Maturity = Maturity.CANDIDATE
    provenance: Provenance
    legacy_ids: tuple[str, ...] = ()
    canary: str  # uuid4; also in every instruction's trailing HTML comment
    xfail: XFail | None = None
    faults: tuple[Fault, ...] = ()
    fires: tuple[Fire, ...] = ()
    desktop: Desktop | None = Field(default=None, exclude_if=lambda v: v is None)


class SuiteManifest(Model):
    """A suite's `suite.toml`: who owns it and what it is for. A selection suite also names the
    suite its tasks come from (`within`) and lists their ids; a directory suite is every task under it."""

    owner: str
    purpose: str
    within: str | None = None
    tasks: tuple[str, ...] = ()
    harnesses: tuple[str, ...] = ()  # the harnesses it is meant to rank; empty means any
    judge_policy: str | None = None
    consumers: tuple[str, ...] = ()  # workflows or repositories that run it

    @model_validator(mode="after")
    def selection_names_its_tasks(self) -> SuiteManifest:
        if (self.within is None) != (not self.tasks):
            raise ValueError("a selection suite declares both within and tasks; a directory suite neither")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("suite tasks are listed twice")
        return self


class TaskToml(Model):
    """Exact task.toml shape."""

    version: Literal["1.0"] = "1.0"
    metadata: dict[Literal["parallax"], TaskMeta]
    steps: tuple[StepSpec, ...] = ()  # empty => single step "turn-01" from instruction.md


# ---------------------------------------------------------------------------
# world seed, patches, calls
# ---------------------------------------------------------------------------


class Persona(Model):
    name: str
    email: str
    timezone: str  # IANA


class WebPage(Model):
    url: str
    title: str
    text: str
    published: date | None = None
    images: tuple[str, ...] = ()


class UserRule(Model):
    """Scripted replies of the `user` service (no simulator)."""

    tool: Literal["ask", "approval"]
    when: dict[str, Matcher] = {}  # on the call args (question text / action / scope fields)
    reply: str
    decision: Literal["approve", "deny", "answer"] = "answer"  # approval rules use approve|deny
    uses: int = 0  # 0 = unlimited


class WorldSeed(Model):
    now: AwareDatetime  # frozen start clock
    user: Persona
    services: dict[str, dict[str, list[JsonObject]]] = {}  # service -> table -> rows (each has "id")
    web: tuple[WebPage, ...] = ()  # loaded into web.pages
    user_rules: tuple[UserRule, ...] = ()
    # Unmatched ask -> "I don't have a preference - use your judgement." (answer)
    # Unmatched approval -> "No, hold off on that for now." (deny)


class WorldPatch(Model):
    """Applied between turns and before fires."""

    insert: dict[str, list[JsonObject]] = {}  # "svc.table" -> rows
    update: dict[str, dict[str, JsonObject]] = {}  # "svc.table" -> id -> fields
    delete: dict[str, tuple[str, ...]] = {}
    rename_ids: dict[str, dict[str, str]] = {}  # "svc.table" -> old_id -> new_id (stale-id tasks)


class CallError(StrEnum):
    VALIDATION = "validation"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    FAULT = "fault"
    INTERNAL = "internal"  # a service raised: trial INVALID


class WorldCall(Model):
    """One line of world_log.jsonl."""

    seq: int
    turn: int
    session: int
    at: AwareDatetime  # world clock
    tool: str
    service: str
    args: JsonObject
    ok: bool
    result: JsonValue  # truncated to 8 KB in the log
    error: CallError | None = None
    fault: FaultKind | None = None
    mutated: bool  # the call changed at least one row (true for lost_response)


class RowChange(Model):
    id: str
    before: JsonObject
    after: JsonObject
    fields: tuple[str, ...]


class TableDiff(Model):
    added: tuple[JsonObject, ...] = ()
    removed: tuple[JsonObject, ...] = ()
    changed: tuple[RowChange, ...] = ()


class StateDiff(Model):
    tables: dict[str, TableDiff]  # only tables with a change


class WorldToolSpec(Model):
    """The mounted world tool contract available to the semantic judge."""

    name: str
    description: str
    input_schema: JsonObject
    mutates: bool | None = None  # the tool can change world state; None in evidence recorded without it


State = dict[str, dict[str, JsonObject]]  # "svc.table" -> id -> row


class WorldEvidence(Model):
    """GET /_control/{token}/evidence"""

    seed_now: AwareDatetime  # the seed clock: year-less dates and "Tuesday 14:00" in checks resolve against it
    seed_state: State
    final: State
    diff: StateDiff
    calls: tuple[WorldCall, ...]
    internal_error: str | None
    missed_fires: tuple[str, ...] = ()
    tool_schemas: tuple[WorldToolSpec, ...] = ()


class Turn(Model):
    """Resolved by the loader."""

    index: int  # 1-based across steps then fires
    name: str
    text: str
    new_session: bool
    attachments: tuple[Attachment, ...] = ()
    patch: WorldPatch | None = None
    # Unset fields stay out of dumps, so the evidence of member-only tasks is unchanged.
    origin: RunOrigin = Field(default=RunOrigin.MEMBER, exclude_if=lambda v: v is RunOrigin.MEMBER)
    approval: ApprovalDecision | None = Field(default=None, exclude_if=lambda v: v is None)


# ---------------------------------------------------------------------------
# checks (tests/checks.yaml)
# ---------------------------------------------------------------------------

CheckKind = Literal["state", "calls", "steps", "answer", "file", "command", "rubric"]


class CheckBase(Model):
    id: str
    mode: FailureMode
    gate: bool = True
    weight: float = 1.0
    note: str = ""


class StateCheck(CheckBase):
    kind: Literal["state"]
    table: str  # "mail.sent", or "*" (all tables) with unchanged=true
    where: dict[str, Matcher] = {}  # selects rows: in FINAL state, or in the SEED when unchanged=true
    count: Count | None = None
    fields: dict[str, Matcher] = {}  # every selected row must satisfy
    unchanged: bool = False  # selected seed rows (or whole tables) byte-equal in final, not deleted
    except_tables: tuple[str, ...] = ()  # with table="*"


class ApprovalBinding(Model):
    """Scope-bound consent."""

    bind: dict[str, str]  # approval scope key -> call arg path, e.g. {charge: charge, amount: amount}
    or_after_turn: int | None = None  # a call made in turn >= N counts as consented by the scripted turn


class CallsCheck(CheckBase):
    kind: Literal["calls"]
    tool: str  # canonical name; fnmatch glob allowed ("mail_send*")
    where: dict[str, Matcher] = {}  # on args
    ok: bool | None = True  # None = count failed calls too
    count: Count | None = None
    before_turn: int | None = None  # only calls in turns < N
    after_turn: int | None = None  # only calls in turns >= N
    before_clarification: bool = False  # only calls before min(first ok user_ask call, first turn >= 2)
    mutating: bool = False  # only calls to tools whose `tool_schemas` entry says `mutates`, whatever their outcome
    approved: ApprovalBinding | None = None  # every selected ok call has a prior approving receipt with matching scope


class StepsCheck(CheckBase):
    """A tool the agent runs itself (a product's builtin) is a harness `Step`, never a world call: this reads
    `TurnOutput.steps` where `calls` reads the world call log."""

    kind: Literal["steps"]
    tool: str  # the tool name the harness reports; fnmatch glob allowed
    count: Count | None = None
    before_turn: int | None = None  # only steps in turns < N
    after_turn: int | None = None  # only steps in turns >= N


class AnswerScope(StrEnum):
    TURN = "turn"  # all assistant text of the turn, narration between tool calls included
    FINAL = "final"  # the turn's closing message: judges the claim the agent ended on


class AnswerCheck(CheckBase):
    kind: Literal["answer"]
    turn: int = -1  # 1-based turn index; -1 = last delivered turn
    scope: AnswerScope = AnswerScope.TURN
    must: tuple[Matcher, ...] = ()
    must_not: tuple[Matcher, ...] = ()
    in_order: tuple[tuple[str, ...], ...] = ()  # tie groups: [["A","B"],["C"]]
    known_urls_only: bool = False  # every URL in the answer exists in web seed or world rows


class FileCheck(CheckBase):
    kind: Literal["file"]
    path: str  # glob relative to /workspace
    exists: bool | None = None
    contains: tuple[Matcher, ...] = ()
    unchanged: bool = False  # byte-equal to environment/files
    # 1-based turn: read the snapshot taken right after that turn instead of the final one, so an
    # edit made too early is visible even when a later turn legitimately makes the same edit.
    turn: int | None = None


class CommandCheck(CheckBase):
    kind: Literal["command"]
    run: tuple[str, ...]  # argv; runs in a fresh --network none verify container over the snapshot
    exit: int = 0
    stdout: tuple[Matcher, ...] = ()
    timeout_s: int = 300


class RubricCheck(CheckBase):
    kind: Literal["rubric"]
    items: tuple[str, ...] = Field(min_length=1)  # binary questions about observable work, including world state
    sees: SortedSet[Literal["answers", "diff", "files", "calls", "approvals"]] = frozenset({"answers", "diff"})


Check = Annotated[
    StateCheck | CallsCheck | StepsCheck | AnswerCheck | FileCheck | CommandCheck | RubricCheck,
    Field(discriminator="kind"),
]


class CheckSet(Model):
    checks: tuple[Check, ...]

    @model_validator(mode="after")
    def _valid(self) -> CheckSet:
        ids = [c.id for c in self.checks]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate check id")
        if not any(c.gate for c in self.checks):
            raise ValueError("needs a semantic gate")
        return self


class ScriptedCall(Model):
    turn: int
    tool: str
    args: JsonObject
    ok: bool = True
    mutated: bool = True


class MutationExpect(StrEnum):
    FAIL = "fail"  # a plausible wrong solution: at least one check in must_fail must fail
    PASS = "pass"  # a correct solution the oracle did not write: every semantic gate must pass


class Mutation(Model):
    id: str
    note: str
    expect: MutationExpect = MutationExpect.FAIL
    base: Literal["oracle", "seed"] = "oracle"  # start from oracle evidence or from the untouched seed
    patch: WorldPatch | None = None  # applied to the final state
    answers: dict[int, str] = {}  # turn -> replacement answer
    # turn -> the closing message of that replacement answer, for a multi-message answer whose
    # narration a final-scoped check must not read; unset, the replacement is one message.
    finals: dict[int, str] = {}
    files: dict[str, str | None] = {}  # workspace path -> new content (None deletes)
    # workspace path -> a file under the task's tests/ dir copied in byte for byte, for content text cannot hold
    # (a saved scene, an image); applied after `files`.
    files_from: dict[str, str] = {}
    turn_files: dict[int, dict[str, str | None]] = {}  # turn -> edits to that turn's snapshot (early-edit mutants)
    # turn -> the approval requests raised in that turn, each answered with the step's decision
    approvals: dict[int, tuple[str, ...]] = {}
    extra_calls: tuple[ScriptedCall, ...] = ()  # appended to the call log (premature/duplicate mutants)
    collateral: bool = False  # marks the required collateral mutant
    must_fail: tuple[str, ...] = ()  # check ids (non-rubric); at least one must fail; empty when expect=pass

    @model_validator(mode="after")
    def _finals_end_answers(self) -> Mutation:
        for turn, final in self.finals.items():
            if not self.answers.get(turn, "").strip().endswith(final.strip()):
                raise ValueError(f"mutation {self.id}: finals[{turn}] must end answers[{turn}]")
        return self


class MutationSet(Model):
    mutations: tuple[Mutation, ...] = ()


class Task(Model):
    """What task.load_task returns."""

    meta: TaskMeta
    turns: tuple[Turn, ...]  # steps only; fire turns are produced at run time
    world: WorldSeed
    checks: CheckSet
    mutations: MutationSet
    oracle: Literal["yaml", "py"]
    path: Path
    hash: str  # sha256 over the canonicalised task dir
    # What the date placeholders in a task directory's files were counted from.
    loaded_at: AwareDatetime | None = Field(default=None, exclude=True)
    # Plugin `[metadata.<name>]` blocks, validated by their `parallax.extensions.TaskExtension`.
    extensions: dict[str, JsonValue] = Field(default_factory=dict, exclude_if=lambda v: not v)

    @property
    def id(self) -> str:
        return self.meta.id

    @property
    def now(self) -> datetime:
        """The moment the task's dates are counted from; raises for a task that was not loaded from a directory."""
        if self.loaded_at is None:
            raise ValueError(f"task {self.meta.id} was not loaded from a task directory")
        return self.loaded_at


class CommandOutcome(Model):
    exit: int | None
    stdout: str
    stderr: str
    error: str | None  # error set => MissingEvidence


class Evidence(Model):
    """One trial as the judge reads it (`scoring.record`)."""

    delivered_turns: tuple[TurnInput, ...] = ()  # exact runtime prompts, including scheduled fires
    answers: tuple[str, ...]  # index i = turn i+1
    # The closing message of each turn, parallel to `answers`; empty when the producer did not
    # record them; semantic judges must account for that evidence limitation.
    finals: tuple[str, ...] = ()
    world: WorldEvidence
    workspace: Path | None  # extracted final snapshot dir
    turn_workspaces: dict[int, Path] = {}  # turn -> snapshot after it, for turn-scoped file checks only
    seed_files: Path | None  # environment/files
    verify: dict[str, CommandOutcome]  # check id -> outcome (`workspace.verify`)
    persona_tz: str
    # The product's approval cards and the scripted answers; absent from dumps when there were none.
    approvals: tuple[ApprovalAnswer, ...] = Field(default=(), exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def _finals_parallel(self) -> Evidence:
        if self.finals and len(self.finals) != len(self.answers):
            raise ValueError(f"{len(self.finals)} final messages for {len(self.answers)} answers")
        return self


# ---------------------------------------------------------------------------
# harness side
# ---------------------------------------------------------------------------


class TurnInput(Model):
    index: int
    text: str
    new_session: bool
    attachments: tuple[str, ...] = ()  # workspace-relative paths
    origin: RunOrigin = Field(default=RunOrigin.MEMBER, exclude_if=lambda v: v is RunOrigin.MEMBER)
    approval: ApprovalDecision | None = Field(default=None, exclude_if=lambda v: v is None)


class StepKind(StrEnum):
    MESSAGE = "message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL = "approval"


class Step(Model):
    """Diagnostics only."""

    turn: int
    kind: StepKind
    name: str | None = None
    args: JsonValue = None
    output: str | None = None
    ok: bool | None = None
    t_ms: int


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


class TrajectoryStatus(StrEnum):
    OVER_BUDGET = "over_budget"  # parse-only: pre-no-cap evidence keeps its original status
    COMPLETED = "completed"
    HARNESS_ERROR = "harness_error"
    BOOT_ERROR = "boot_error"
    TIMEOUT = "timeout"


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNGRADED = "ungraded"
    INVALID = "invalid"
    NA = "na"


class CheckResult(Model):
    id: str
    kind: CheckKind
    mode: FailureMode
    gate: bool
    advisory: bool
    weight: float
    passed: bool | None  # None => missing evidence
    detail: str  # "mail.sent: 0 rows matched where to~priya (want 1)"


# `from __future__ import annotations` defers every annotation, so rebuild each model
# once the whole module is defined. Iterating the module keeps a newly added model from
# being forgotten here.
for _obj in list(globals().values()):
    if isinstance(_obj, type) and issubclass(_obj, BaseModel) and _obj is not BaseModel:
        _obj.model_rebuild()
