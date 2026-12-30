"""`parallax` command line: run, show, compare and check.

Exit codes: 0 ok; 1 a failed check, or a run with too few verdicts to say anything; 2 usage error; 3 environment.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from parallax import __version__
from parallax.judge import panel_models
from parallax.models import Task
from parallax.task import SelectError, TaskError, discover, lint, lint_suites, resolve, suite_roots
from parallax.world.hosting import HostingError

if TYPE_CHECKING:
    from inspect_ai.model import Model

    from parallax.campaign import Trial
    from parallax.paired import Side

OK, FAILED, USAGE, ENVIRONMENT = 0, 1, 2, 3
RUNS = Path("runs")
NO_MODEL = "none/none"  # Inspect's name for it; the controls call none
JUDGE_SHARE = 0.25  # of each trial's reserve, which its agent cannot spend
MAX_TOKENS = 32_000  # one reply's limit, so the budget can hold a call before it is sent
NO_VERDICT_SHARE = 0.1  # above it a run measures the environment, not the agent
logger = logging.getLogger("parallax")


class UsageError(Exception):
    """A bad invocation: exit 2 with the message."""


class EnvironmentFault(Exception):
    """What a run needs is missing from this machine: exit 3 with the message."""


def csv(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


def tasks_for(terms: Sequence[str], extra_roots: Sequence[Path]) -> list[Task]:
    tasks = resolve(list(terms), extra_roots)
    if not tasks:
        raise UsageError(f"SELECT {' '.join(terms) or '(all)'} matched no tasks")
    return tasks


def priced_judges(a: argparse.Namespace, models: Sequence[str] = ()) -> list[Model]:
    """The panel, once the budget knows what every model of this campaign can cost."""
    from parallax import plan

    judges = plan.judges(panel_models(a.judge))
    with httpx.Client(timeout=30) as client:
        for model in dict.fromkeys([*map(str, judges), *models]):
            plan.price(model, client)
    return judges


def cmd_run(a: argparse.Namespace) -> int:
    from inspect_ai.model import GenerateConfig

    from parallax import agents, campaign, plan
    from parallax.extensions import check_lanes
    from parallax.paired import summary
    from parallax.scenario import evaluation
    from parallax.scoring import judged

    names = csv(a.harness)
    if len(set(names)) != len(names) or not names:
        raise UsageError(f"--harness names each harness once, got {a.harness!r}")
    products = {name: agents.load(name) for name in names}
    selected = tasks_for(a.select, a.tasks)
    check_lanes(selected, names, a.concurrency)
    tasks, left_out = plan.eligible(selected, products)
    out: Path = a.out or RUNS / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    for task, why in left_out.items():
        print(f"left out: {task}: {why}")
    if not tasks:
        raise UsageError("no selected task can be run by every harness")
    print(f"{len(tasks)} tasks x {len(names)} harnesses x {a.repeats} repeats -> {out}")
    models = {name: m for name, product in products.items() if (m := a.model or product.default_model)}
    for name, model in models.items():
        print(f"{name}: {model}")
    if a.dry_run:
        print("\n".join(t.id for t in tasks))
        return OK
    for name, product in products.items():
        if product.needs_model and name not in models:
            raise UsageError(f"{name} runs on the model you name: give --model")
    for name, model in models.items():
        if not model.startswith(plan.OPENROUTER):
            # Any other client retries on its own, where the budget cannot see it.
            source = "--model" if a.model else f"{name} default"
            raise UsageError(
                f"{source} requires an OpenRouter model such as {plan.OPENROUTER}vendor/name, got {model!r}"
            )
    judges = priced_judges(a, list(models.values()))
    config = GenerateConfig(max_tokens=MAX_TOKENS)
    evals = [
        evaluation(
            tasks, product.open, judged(), name=name, repeats=a.repeats, deadline_s=a.deadline, left_out=left_out,
            version=product.version, model=plan.agent(models[name], config) if name in models else None,
            sandbox=("docker", str(product.compose)) if product.compose else None,
        )
        for name, product in products.items()
    ]  # fmt: skip
    trials = campaign.run(
        evals, out, model=plan.agent(NO_MODEL, config), judge=judges,
        budget_usd=a.budget, reserve_usd=a.reserve, judge_usd=JUDGE_SHARE * a.reserve, retries=a.retries,
        max_samples=a.concurrency,
    )  # fmt: skip
    print(summary(out))
    must_start(trials)
    lost = sum(t.outcome is not campaign.Outcome.VALID for t in trials) / len(trials)
    if lost > NO_VERDICT_SHARE:
        print(f"{lost:.0%} of trials have no verdict: this run measures the environment, not the agent")
        return FAILED
    return OK


def must_start(trials: Sequence[Trial]) -> None:
    from parallax.campaign import Outcome

    if all(t.outcome is Outcome.MISSING for t in trials):
        raise EnvironmentFault("no trial started: " + "; ".join(sorted({t.detail for t in trials})))


def cmd_show(a: argparse.Namespace) -> int:
    from parallax.paired import harnesses, summary

    if not harnesses(a.run):
        raise UsageError(f"{a.run}: no saved run there")
    print(summary(a.run))
    return OK


def cmd_compare(a: argparse.Namespace) -> int:
    from parallax.paired import compare, render

    left, right = (named_side(spec) for spec in (a.left, a.right))
    print(render(compare(left, right)))
    return OK


def named_side(spec: str) -> Side:
    """`DIR:HARNESS`, or `DIR` alone when its campaign ran one harness."""
    from parallax.paired import harnesses, side

    log_dir, _, name = spec.rpartition(":") if not Path(spec).is_dir() else (spec, "", "")
    if not log_dir or not Path(log_dir).is_dir():
        raise UsageError(f"{spec}: no such run directory")
    found = [name] if name else harnesses(Path(log_dir))
    if len(found) != 1:
        raise UsageError(f"{spec} ran {', '.join(found) or 'nothing'}: name one as {spec}:HARNESS")
    return replace(side(Path(log_dir), found[0]), name=f"{Path(log_dir).name}:{found[0]}")


def cmd_check(a: argparse.Namespace) -> int:
    from parallax import campaign, controls, plan

    tasks = tasks_for(a.select, a.tasks)
    problems = [(t.id, p) for t in tasks for p in lint(t)]
    suites = suite_roots()
    problems += [("suites", p) for p in lint_suites(discover(r for rs in suites.values() for r in rs), suites)]
    for task_id, p in problems:
        print(f"{task_id}: {p}")
    print(f"{len(tasks)} tasks, {len(problems)} problems")
    if problems or a.lint_only:
        return FAILED if problems else OK
    if a.budget is None or a.reserve is None:
        raise UsageError("the controls are judged by paid models: give --budget and --reserve, or --lint-only")
    tasks, left_out = plan.eligible(tasks, {})
    for task, why in left_out.items():
        print(f"not checked: {task}: {why}")
    if not tasks:
        raise UsageError("no selected task can be checked")
    out: Path = a.out or RUNS / f"check-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    trials = campaign.run(
        controls.evaluations(tasks, a.account), out, model=NO_MODEL, judge=priced_judges(a),
        budget_usd=a.budget, reserve_usd=a.reserve, judge_usd=JUDGE_SHARE * a.reserve,
    )  # fmt: skip
    must_start(trials)
    ok, said = controls.report(out)
    print(said)
    return OK if ok and not left_out else FAILED


def add_select(p: argparse.ArgumentParser) -> None:
    p.add_argument("select", nargs="*", metavar="SELECT", help="suites, task ids/globs/paths, filters")
    p.add_argument("--tasks", type=Path, action="append", default=[], metavar="DIR", help="extra task root")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parallax", description="Evaluate agent harnesses against simulated worlds.")
    parser.add_argument("--version", action="version", version=f"parallax {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run the same tasks against one or more harnesses, inside a budget")
    add_select(p)
    p.add_argument("--harness", required=True, metavar="NAME[,NAME]")
    p.add_argument(
        "--model", help="override each harness default with one OpenRouter model, e.g. openrouter/vendor/name"
    )
    p.add_argument("--judge", default="", metavar="M[,M]", help="OpenRouter ids (default: PARALLAX_JUDGE_MODELS)")
    p.add_argument("--budget", type=float, required=True, metavar="USD", help="all the campaign may spend")
    p.add_argument("--reserve", type=float, required=True, metavar="USD", help="what each trial holds of it first")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--retries", type=int, default=1, help="more attempts for trials a fault stopped")
    p.add_argument("--concurrency", type=int, default=4, help="trials at once, for each harness")
    p.add_argument("--deadline", type=float, default=1800, metavar="SECONDS", help="what each trial is given")
    p.add_argument("--out", type=Path, metavar="DIR", help="where the logs go; an unfinished run there is resumed")
    p.add_argument("--dry-run", action="store_true", help="list the tasks; run nothing")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("show", help="one run: each harness's tally, and every trial that did not pass")
    p.add_argument("run", type=Path, metavar="DIR")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("compare", help="two harnesses, or two runs of one, trial by trial")
    p.add_argument("left", metavar="DIR[:HARNESS]")
    p.add_argument("right", metavar="DIR[:HARNESS]")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("check", help="task lint, then oracle=1, null controls=0 and mutants killed")
    add_select(p)
    p.add_argument("--lint-only", action="store_true", help="lint the tasks; run no controls")
    p.add_argument("--judge", default="", metavar="M[,M]", help="OpenRouter ids (default: PARALLAX_JUDGE_MODELS)")
    p.add_argument("--budget", type=float, metavar="USD", help="all the controls may spend")
    p.add_argument("--reserve", type=float, metavar="USD", help="what each control holds of it first, mutants included")
    p.add_argument("--account", metavar="EMAIL", help="run the controls with the user signed in as EMAIL")
    p.add_argument("--out", type=Path, metavar="DIR", help="where the logs go; an unfinished check there is resumed")
    p.set_defaults(func=cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    func: Callable[[argparse.Namespace], int] = args.func
    try:
        return func(args)
    except (UsageError, TaskError, SelectError, ValueError) as exc:
        print(f"parallax: {exc}", file=sys.stderr)
        return USAGE
    except (EnvironmentFault, HostingError, httpx.HTTPError) as exc:
        print(f"parallax: environment: {exc}", file=sys.stderr)
        return ENVIRONMENT
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        # Inspect's word for a missing key or tool. Its one home is private, and importing it takes a second.
        from inspect_ai._util.error import PrerequisiteError

        if not isinstance(exc, PrerequisiteError):
            raise
        print(f"parallax: environment: {exc}", file=sys.stderr)
        return ENVIRONMENT


if __name__ == "__main__":
    sys.exit(main())
