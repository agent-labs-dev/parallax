# Results in Langfuse

Every Parallax run is recorded in a [Langfuse](https://langfuse.com) project,
which is the only store of results. Parallax stays the evaluator: Langfuse holds
what a run measured, and nothing there is re-run or re-judged. The
[quickstart](quickstart.md) covers configuration and the commands; this page
describes what is recorded and how runs are compared.

## What is recorded

| Parallax | Langfuse |
|---|---|
| a task at a version | a dataset item `<dataset>:<task>@v<version>` in the dataset named by `--dataset` (default `parallax`) |
| one harness/model row of a run | an experiment named `<start> <harness>/<model> <run id>` |
| one task in that row (all repeats) | an experiment item, whose trace is named after the task and versioned by the row |
| per-task results | scores: `outcome` (pass, fail, flaky, invalid), `pass_rate`, `partial_credit`, `cost_usd`, `agent_seconds` |
| one trial (task, repeat, attempt) | a trace of its own named `<task> r<repeat>` (` a<attempt>` for a retry) in the run's session, written live |
| per-trial results | trial trace scores: `verdict` (its reason as the comment), `partial_credit`, `cost_usd`, and `check:<id>` (passed, failed or no evidence, with what the check found) |
| per-row results | experiment scores: `pass_at_1`, `pass_all_repeats` (pass^k), `partial_credit`, `cost_per_task_usd`, `agent_p50_seconds`, `valid_trials`, `invalid_trials` |

Each experiment item's output holds the task's verdicts, the checks that
failed, cost, timing, harness version and config hash, the models that served
the trials, and a record of every repeat. It also carries an **evidence zip**:
the task's trial directories, every result row including retried attempts, and
the run's own files. Trace tags (`parallax-run:`, `harness:`, `model:`, `area:`) filter
Langfuse's trace and score views to one run, harness, model or area.

## Trial traces

While a run goes, each trial attempt writes a trace of its own into the run's
session in the `parallax-live` environment. `parallax run` prints the session's
page when it starts, and each result row's `trace_url` links its trial's trace.
The trace's input is the task's prompt and its output the agent's final
response, every turn's answer and the traces of the agent's own turns the
harness reported. The verdict, its reason and every check go on it as scores
and metadata, and its tags (`area:`, `task:`, `verdict:`) filter the session.
The trial's start and finish events and its judge calls nest beneath it.

The trace id is fixed before the harness starts and handed to it as
`Trial.trace_id` with `Trial.session_id`: a harness that traces the agent's
turns writes them into that trace, or reports them through the
`TrialTraceLinks` hook (`trial_trace_links()`, URLs or trace ids), which the
row keeps as `trace_links`. What it reports through `trial_details()`, such as
the user the agent signed in as, lands in the trace's metadata.

Every trace a run writes, live or uploaded, carries the tag
`parallax-run:<run id>`, the id `--run-id` names. A harness that tags the
agent's own traces the same makes one Langfuse filter show the whole run.

Experiment metadata records what the run measured: the run id, harness
versions and config hashes, judge models and a judge policy hash, the Parallax
version and revision, repeats, isolation, and every `--meta KEY=VALUE` given to
`parallax run`.

A cost that was not observed stays unknown and is never recorded as 0. Costs are
the provider's measured usage, not invoice verification.

Experiments are recorded through OpenTelemetry span attributes, as the Langfuse
SDK's experiment runner records them, which needs Langfuse Cloud or self-hosted
Langfuse v4.59.0 or later.

## Uploads

A run uploads itself when it finishes. Parallax seals the run directory (every
file with its hash), pushes it, then reads every field back and downloads each
evidence zip to check its bytes. The local directory is deleted only when all of
it matches.

Successful verification writes `<run-directory>.verified.json` beside the run
directory before deleting it. The receipt records the run, project and dataset,
the verified file hashes, and experiment ids and URLs. It proves upload
verification only: the command still fails if the run exceeds the invalid-trial
limit. A seal (`upload.json`) alone does not prove remote verification.

Every write lands on a fixed id: an experiment's id derives from the project,
dataset and experiment name, and each item's trace from the experiment and the
item. So an upload that stopped part way is finished by
`parallax upload --resume`, which writes what is missing and never duplicates
anything. Scores carry the run's start time, so charts place a run when it ran
even if it was uploaded later.

## Experiments written by another tool

A tool that builds `parallax.track.projection.RunSpec`s and records them through the Langfuse SDK
writes the same experiments Parallax does. Parallax reads them back when they carry this shape.

Each experiment's metadata must hold `run_id`, `row` and `judge_policy`. `parallax show` and
`parallax compare` skip an experiment that lacks any of them, and say how many they skipped and
which keys were missing. The other keys decide whether two runs pair:

| key | reader |
|---|---|
| `started_at` | an ISO 8601 time; without it Langfuse's push time dates the experiment |
| `judge_identity` | the declared judging policy's identity; runs with different values do not pair |
| `judge` | a JSON list of judge models; a different list does not pair |
| `harness_versions`, `config_hashes` | JSON lists, one row's values; a difference does not pair |
| `parallax_head` | the Parallax revision; a difference does not pair |

`parallax.track.projection.RESERVED_META` lists every key Parallax writes itself: `--meta` refuses
them, and another writer should leave them to the run's own values.

Each experiment item's input is an `ItemInput` (`task_id`, `task_version`) and its output an
`ItemOutput` (`outcome`, `verdicts`, `failed_checks`, `cost_usd`, `agent_ms`, `harness_version`,
`config_hash`, `actual_models`, `repeats`). `verdicts` is one 0 or 1 per valid repeat: those are the
values `compare` pairs. Its run-level scores should include the numeric `valid_trials` and
`invalid_trials` counts, which `compare` uses for the 10% invalid-share gate, and a `verified` score
of 1.0 on any experiment another run may use as a baseline: a baseline must be verified.

## Versioning

A task's `version` (bumped whenever its grading changes) is part of its item id,
so only trials graded the same way are ever paired. Older experiments keep
pointing at the version they ran.

Runs pair only when they measured the same thing. A row is reported as not
compared, with the reason, when the two runs differ in:

- the judge configuration that graded them (judge policy version, panel
  endpoint and judge models), or a run predates that record;
- the version of a shared task;
- harness versions or configs;
- the Parallax revision.

`--allow-identity-change` compares such runs anyway. `--allow-config-change` pairs
runs whose only difference is the harness config, for an A/B whose treatment is
that config; any other difference still refuses the pair. A run with more than 10%
INVALID trials is never compared, because it measures the environment rather
than the agent.

## Regressions

`parallax compare` takes the paired per-task pass@1 difference over the tasks
both runs share, with a task-clustered bootstrap 95% confidence interval. A row
is **regressed** when the whole interval is below zero, **improved** when it is
above, and **tied** otherwise. Tasks that flipped from passing to failing are
listed for every row, because a flip in a small run deserves a look even when
the row is tied. Under `--fail-on-regression`, a row that could not be compared
fails the gate too: it has not been shown to be free of regressions. For the
power a run gives, see [methodology](methodology.md#statistics).

For automation, `--verdict-file PATH` writes JSON with integer counts
`compared`, `uncompared`, and `regressed`. Regressed rows are included in
`compared`. Both `uncompared` and `regressed` can be positive in the same
run. The file must be new and is never overwritten. Read it only after exit
code 0 or 1. A missing file or other exit code means the comparison did not
produce a usable verdict. The report text and `--fail-on-regression` exit code
stay the same.

Each compared row links to Langfuse's side-by-side view of the two experiments,
which shows every score and the recorded repeats item by item.
