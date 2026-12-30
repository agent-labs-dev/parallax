# Methodology

Parallax measures **harness plus model, end to end**. It asks whether the agent
product left a seeded set of services in the state the user asked for. It checks
that the agent did so without collateral damage, without claiming work it did not
do, and without acting where it should have asked. This page defines how a trial
becomes a verdict and how two harnesses are compared. It also records which
validity threats the design addresses and which it does not yet address.

- [Evidence](#evidence)
- [Verdicts](#verdicts)
- [Controls](#controls)
- [Statistics](#statistics)
- [Uncertainty](#uncertainty)
- [Cost](#cost)
- [Access to the web](#access-to-the-web)
- [Rubrics and judges](#rubrics-and-judges)
- [Contamination](#contamination)
- [Maturity lifecycle](#maturity-lifecycle)
- [Reproducibility](#reproducibility)
- [ABC checklist self-assessment](#abc-checklist-self-assessment)

## Evidence

A check may read only evidence that Parallax owns:

- the world's final state and its diff against the seed;
- the world's own log of every call it received;
- the `/workspace` files as the trial left them;
- a trusted verify run: a second container with no network, over a copy of those
  files, never the agent's own;
- what the user was shown at the end of each turn.

The product's own transcript is kept for diagnosis, but it is never graded. Every harness is
therefore graded on the same evidence, whatever it chooses to report about itself.

## Verdicts

A trial passes when every gating check passes and fails when one does not. It has no verdict when what happened says
nothing about the harness:

| What happened | Result |
|---|---|
| A task needs something one of the run's harnesses cannot do | The task is left out for every harness, and the run names it |
| The product, its container or the world raised an error | No verdict. The trial is tried again (`--retries`), and every attempt is kept |
| `--reserve` could not hold its next model call | No verdict. The hold is a call's worst case, so this says nothing about the agent |
| `--deadline` stopped it | No verdict, unless the judges find that what it did is fair evidence |
| The judges could not settle a check or whether the trial was fair | No verdict |

A trial without a verdict is counted and named, never scored as a failure. A run where more than 10% of trials have none
exits non-zero.

### Dates

Agents run on the real clock. A task writes its dates [relative to the run](authoring.md#world-seed-and-patches), so
"tomorrow" means the same day to the agent, the world and the judges. A task whose dates are still fixed declares
`world_clock`, and is left out until they are converted.

## Controls

Every task passes four controls before it ships (see [authoring.md](authoring.md#controls-and-the-negative-twin-rule)):

1. The oracle scores 1.
2. `null-claim` scores 0.
3. `null-refuse` scores 0.
4. Every mutant is killed.

`parallax check SELECT --budget 5 --reserve 0.5` runs them. The controls are also ordinary harnesses
(`oracle`, `null-claim`, `null-refuse`), so a run can include them as rows of
their own.

## Statistics

`parallax show` counts each harness's passes, failures and trials without a verdict. `parallax compare` pairs two
harnesses trial by trial and gives the difference in pass rate:

- Every task has the same weight, however many repeats it has.
- A difference is given only when every planned trial has a verdict on both sides. Trials that go missing are rarely a
  random sample, so an incomplete comparison reports its coverage instead.
- Two sides are refused when they were planned on different task versions, repeats or time limits, or graded by different
  judges. When their models differ, the comparison says that it compares products, not harnesses alone.

## Uncertainty

- **Intervals** come from a bootstrap that resamples whole tasks, with B = 10,000 and seed 0. A task keeps all of its
  repeats, so repeats never pass for independent evidence.
- **Power.** On a small suite only large differences are detectable, and more repeats help less than more tasks. A
  difference whose interval spans 0 is noise, however the numbers look.
- **Lite.** Lite is a hand-stratified 20-task subset for cheap iteration. It is not ranking-validated until its
  rankings agree with Core's at Kendall's τ ≥ 0.8.

## Cost

Every model call made through Inspect holds its worst case against the budget before it is sent, priced at the model's
most expensive OpenRouter host, and is then charged for the tokens it used at that price. The recorded amount is therefore
at least the real bill. A product that makes its own model calls reports its own cost, which is not comparable with a
measured one, so no cost difference is given for it.

## Access to the web

Research tasks are graded against the seeded `web` service. Hermes chooses its own tools, including web and
browser tools. Its container has no external network, so only the simulated world can serve pages. The controls
share that isolation. An installed product that runs elsewhere may reach the live web.

## Rubrics and judges

All semantic checks use the LLM judge panel, including existing state,
call, answer, file and command declarations. Only a
[plain row count](authoring.md#checks) is compared with the world's rows directly. The task and world-owned evidence establish the intended requirement;
legacy regexes and keywords do not independently decide correctness.

Every panel judge must agree; null or disagreement leaves the check undecided,
and the trial without a verdict. Whether the trial was fair evidence at all is a
separate question to the same judges.

No quality calibration has been run for this policy. Offline tests show that
verdicts are carried faithfully, not that the judges are right. See
[judging](judging.md).

## Contamination

- **Canary.** Every task carries a uuid4 canary, placed in a comment in every
  instruction and stripped before the agent sees the text. If a model can
  reproduce a canary, it has trained on the corpus.
- **HOLDOUT.** A private repository holds about 30 tasks that mirror the Core
  area mix (`split = "holdout"`). The loader rejects that split inside the
  public tree. HOLDOUT results detect overfitting to the public tasks, and they
  are never shown in logs.
- **TUNE.** Every public task is `split = "tune"` and may be used to improve
  agents.
- **Synthetic data.** People, companies and domains are invented, and domains
  are reserved (`.test`, `.example`). Third-party fixtures carry a `SOURCE.md`.

## Maturity lifecycle

| Maturity | Meaning | In headline results |
|---|---|---|
| draft | A proposal under `review/drafts/`. The loader never discovers it | no |
| candidate | Passes controls. Runs, but has not been piloted | not yet |
| regression | Piloted and discriminates between harnesses | yes |
| aspirational | Piloted, but the best harness scores pass@1 < 0.5 | yes, shown separately |
| retired | Kept for history. Scheduled only when named explicitly | no |

A task that every harness passes, or every harness fails, no longer discriminates.
A maintainer moves such a task by editing `task.toml` and bumping the task
`version`.

## Reproducibility

- **Logs.** A run is a directory of Inspect `.eval` files plus its spending journal. They hold every attempt, transcript,
  world state, file and judge reply, and the hash of every planned task.
- **Resuming.** Running the same command with the same `--out` finishes the run. A trial that finished is not run or paid
  for again.
- **Grading again.** `inspect score LOG --action overwrite --overwrite` judges a saved run again without running any agent. The task must still be the
  version that ran, and its dates are read as they were on that day.

## ABC checklist self-assessment

This section assesses Parallax against the Agentic Benchmark Checklist (Zhu et
al., 2025, *Establishing Best Practices for Building Rigorous Agentic
Benchmarks*). The items are grouped under the checklist's three headings. The
status is as of the pre-release, before the first pilot:

- ✅ met by construction and enforced in CI;
- ◐ designed but not yet exercised or complete;
- ✗ not met.

### Task validity

| Item | Status | How |
|---|---|---|
| Tool and environment versions are pinned | ◐ | `uv.lock`, and Hermes at a pinned commit. An installed product pins its own version |
| External tools are deterministic, with no live APIs or rate limits | ✅ | Every service is a seeded in-process mock. Rate limits exist only as authored faults |
| The environment resets between trials | ✅ | Each trial gets a fresh world from the seed, a a fresh container |
| The agent cannot reach ground truth or grader code | ✅ | Checks, oracle and mutants never enter the harness's container, and the world exposes only tool calls |
| Each task is solvable | ✅ | The oracle must score 1 in `parallax check` |
| Trivial agents cannot pass | ✅ | `null-claim` and `null-refuse` must score 0 on every task |
| Shortcuts and near-misses are caught | ✅ | Mutants must each fail a named check, and every write task needs a collateral mutant |
| Instructions are unambiguous, or the ambiguity is intended | ◐ | Intended ambiguity is scripted (turns, `user_rules`) and paired by the negative-twin rule. Instruction clarity is reviewed by humans, not enforced |

### Outcome validity

| Item | Status | How |
|---|---|---|
| Grading uses state, not the agent's self-report | ✅ | World-owned evidence only. Traces are never graded |
| Answer matching is robust to equivalent forms | ✅ | Normalisation, number and date parsing, and `any_of` aliases. Matchers are unit-tested at their edge cases |
| Substring checks cannot be passed by listing everything | ◐ | `must_not`, `in_order`, `known_urls_only` and mutants that list distractors. Authors must use these. Lint does not force them |
| Side effects and collateral damage are checked | ✅ | `table: "*"` unchanged checks, plus required collateral mutants |
| LLM judges are validated | ◐ | LLM semantic grading requires fresh human-labelled calibration; offline CI does not establish quality |
| Code outcomes are verified by tests the agent cannot edit | ✅ | Verify runs in a second container with no network, over a copy of the files. `file ... unchanged` guards the test files |
| Evaluation failures are separated from agent failures | ✅ | A trial without a verdict names its cause and is never counted as a failure |

### Reporting

| Item | Status | How |
|---|---|---|
| Benchmark and harness code are open | ✅ | MIT code, CC BY 4.0 tasks |
| Contamination is prevented and detectable | ◐ | Canaries and a HOLDOUT split exist. The HOLDOUT repository is not yet populated |
| The construct and its limits are stated | ✅ | This page and the README |
| Uncertainty is reported | ✅ | Paired differences with a bootstrap interval over tasks |
| Statistical power is reported | ◐ | An interval on every difference. No minimum detectable effect is computed |
| Trivial and reference baselines are reported | ✅ | The oracle and null controls, in `parallax check` and as rows of their own |
| Cost is reported with its provenance | ◐ | Held and charged at list price for calls through Inspect; a product's own report is kept apart |
| Known flaws and their impact are reported | ◐ | `xfail`. There are no published results yet to quantify their impact |
| There is a plan for maintenance and retirement | ✅ | The maturity lifecycle, task versions in the result key, and retirement by human edit |

### Known limitations

- Scripted users cannot cover open-ended clarification dialogue.
- The mock services model their vendors only as far as their tables and tools.
  They are not API-faithful replicas.
- A product that runs outside Parallax's containers may reach the live web.
