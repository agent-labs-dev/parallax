<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-lockup-dark.svg">
  <img src="assets/brand/logo-lockup.svg" alt="Parallax" width="480">
</picture>

**A reproducible benchmark for agent harnesses, graded on what they did to the world.**

[![ci](https://img.shields.io/github/actions/workflow/status/agent-labs-dev/parallax/ci.yml?branch=main&style=flat-square&label=ci)](https://github.com/agent-labs-dev/parallax/actions/workflows/ci.yml)
[![pypi](https://img.shields.io/pypi/v/parallax-evals?include_prereleases&style=flat-square)](https://pypi.org/project/parallax-evals/)

</div>

Most agent benchmarks score a model inside one fixed scaffold. In production,
though, the model runs inside a product. That product is the **harness**, and it
decides the prompts, tools, memory, retries, approvals and model routing. Two
harnesses on the same model can differ more than two models in the same
harness. Parallax measures the harness and model together, end to end. It runs on
[Inspect](https://inspect.aisi.org.uk), whose log files hold everything a run did:

- **Same tasks, any harness.** Every harness gets the same seeded services (mail,
  chat, calendar, drive, sheets, payments, a scheduler, a seeded web, and more)
  over one MCP server. A task is a directory of data, not code written for one
  harness.
- **Graded on world state, not self-report.** Checks read four things: the
  final service state, the server's own call log, the workspace snapshot and a
  trusted test run. What the harness says it did is kept for diagnosis only.
- **Every task is proven gradeable.** A scripted oracle must pass every task.
  Two null agents must fail it: one claims success and does nothing, the other
  asks a question and does nothing. Seeded near-miss mutants must be caught.
- **Scores and cost.** pass@1 comes with task-clustered confidence
  intervals, and every trial runs inside a budget. Unknown cost stays unknown, never `$0`.
- **Differences, not just scores.** `parallax compare` pairs two harnesses, or two
  runs of one, trial by trial. It gives a difference with a 95% confidence interval
  only when every planned trial has a verdict on both sides.

## Quick start

You need Docker, Python 3.13 and [uv](https://docs.astral.sh/uv/). Releases are
pre-releases, so uv needs `--prerelease allow`:

```sh
uv tool install --prerelease allow parallax-evals
```

Check the install offline, with no keys: this lints the five `conformance`
tasks and should print `5 tasks, 0 problems`.

```sh
parallax check conformance --lint-only
```

Give it an OpenRouter key, which the models and the judges are called with:

```sh
export OPENROUTER_API_KEY=...
```

Run a suite inside a budget, then compare the harnesses:

```sh
parallax run conformance --harness hermes,null-claim --model openrouter/deepseek/deepseek-v4.1-flash-1017 \
  --budget 10 --reserve 1 --out runs/first
parallax compare runs/first:hermes runs/first:null-claim
```

The [quickstart](docs/quickstart.md) walks through the whole workflow.
[Troubleshooting](docs/troubleshooting.md) covers common setup failures.

## Agent harnesses

Parallax compares general-purpose agents: connected services, multi-step work, persistent memory and delegation.
[Hermes](https://github.com/NousResearch/hermes-agent) is built in, with the `oracle`, `null-claim` and `null-refuse`
controls. Any other product is a small Python package: one function that opens it for a trial and answers each turn. It
gets the same world, tasks and judges as the rest. See [adding a harness](docs/adapters.md).

## Suites

| Suite | Tasks | Use |
|---|---|---|
| `core` | Tasks in 10 areas: saas, precision, recovery, safety, code, files, research, restraint, memory, schedule | The benchmark |
| `lite` | 20-task subset of core, weighted to work in connected apps | Quick iteration. It is not ranking-validated until Kendall τ ≥ 0.8 against core |
| `hard` | 20-task subset of core: long, vague work across 3 or more connected apps, with more data and traps | Longer workflows after lite |
| `flagship` | 10-task subset of core, one per kind of everyday assistant work | The headline cross-harness comparison |
| `versus` | 5-task subset of core: long multi-app work, research, prompt injection, asking before guessing, honest recovery | Comparing whole agent products; every task needs only the world's tools |
| `conformance` | 5 capability canaries | Checking a new adapter before it is compared |

Each suite's `suite.toml` names its owner and purpose; a subset suite such as `lite` lists its task ids
there, with `within` naming the suite they come from. `parallax check --lint-only` checks every listed id.

A selection can mix suites, task ids, globs, paths and filters, for example
`parallax run core area=safety 'requires<=mcp,multi_turn' ...`. Plugin packages
add suites through the `parallax.suites` entry point, and private task roots are
added with `--tasks DIR`; a draft under such a root, such as `review/drafts`, is selectable by id.
A plugin suite's first root holds its `suite.toml`.

## Adding a task

A task is a Harbor-compatible directory. It holds `task.toml`, one instruction
per turn, a seed for the world, `checks.yaml`, `mutations.yaml`, and an oracle.
It ships only when `parallax check` passes. See
[docs/authoring.md](docs/authoring.md) for the format, the check kinds and the
lint rules, and [docs/taxonomy.md](docs/taxonomy.md) for the failure modes.
New tasks start as proposals in [review/drafts/](review/drafts/README.md).

## Methodology

[docs/methodology.md](docs/methodology.md) covers these topics:

- verdicts, and when a trial has none;
- the statistics;
- cost;
- judge calibration;
- contamination controls (canaries and a private holdout);
- the task maturity lifecycle;
- a self-assessment against the Agentic Benchmark Checklist.

## Status

Pre-release. No comparison has been published yet. The [roadmap](docs/roadmap.md) says what comes first.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Code is licensed under [MIT](LICENSE). Task data under `tasks/` is
licensed under [CC BY 4.0](LICENSE-DATA). Third-party fixtures keep their own
licences, which are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
