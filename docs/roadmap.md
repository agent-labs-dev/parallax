# Roadmap

Parallax is in pre-release. This page is directional, not a commitment to dates.

## Focus

Parallax compares whole agent products on the same tasks: products a person would use for mail, calendars, documents,
research and scheduled work. Running, sandboxing and logging are [Inspect](https://inspect.aisi.org.uk)'s job. Parallax
keeps the tasks, the simulated world, the grading and the paired comparison.

## Next

- **A first published comparison** on the `versus` suite, with its budget, coverage and transcripts.
- **Dates relative to the run.** Tasks whose dates are fixed are left out until their dates are written from `{now}`.
- **Judge calibration** against held-out human labels. Offline tests show that verdicts are carried faithfully, not that
  the judges are right.
- **A populated holdout split** in its private repository, mirroring `core`, to detect overfitting to the public tasks.
- **More harnesses**, each passing the `conformance` tasks before its results are compared.

## Not planned

- **A heuristic quality grader.** Answers are judged by the LLM panel or left without a verdict.
- **An execution engine of its own.**
- **Copies of other benchmarks.** Inspect runs those directly.
