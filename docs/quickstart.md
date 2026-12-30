# Quick start

From installing Parallax to comparing two agent harnesses on the same tasks. For the ideas behind the numbers, read
[methodology](methodology.md).

## Requirements

- Python 3.13 or newer, and [uv](https://docs.astral.sh/uv/).
- Docker with Compose, where harnesses run.
- An OpenRouter key. The models under test and the judges are called with it, and both cost money.

## Install

```sh
uv tool install --prerelease allow parallax-evals
parallax --version
```

To work on Parallax itself, see [CONTRIBUTING.md](../CONTRIBUTING.md).

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | The models under test and the judge panel |
| `PARALLAX_JUDGE_MODELS` | Optional: the judge panel, as OpenRouter ids. Unset, it is DeepSeek V4.1 Flash 1017 |
| `PARALLAX_JUDGE_PROVIDERS` | Optional: the only OpenRouter hosts the judges may be served by |

## Check the tasks

```sh
parallax check lite --lint-only
```

This reads each task's structure, offline and free.

## Run

```sh
parallax run conformance --harness hermes,null-claim \
  --budget 10 --reserve 1 --out runs/first
```

Every harness gets the same tasks, starting worlds, `--repeats`, `--deadline` and judges. A selected task that one of
them cannot attempt is run by none, and the run names it. Add `--dry-run` to list the tasks and spend nothing.

- **Models.** Leave out `--model` for a product comparison. The pinned Hermes CLI defaults to
  `openrouter/z-ai/glm-5.3` on OpenRouter. Products that make their own calls choose their own models.
  Pass `--model openrouter/vendor/name` to request the same model for every harness. Check the choices with
  `--dry-run`. Resuming a run checks each harness against its saved model.
- **Budget.** `--budget` is all the campaign may spend, judges included. Each trial holds `--reserve` of it before it
  starts, and a quarter of that is kept for its judges. Every model call holds its worst case first, priced at the
  model's most expensive OpenRouter host, so the real bill is at most what the budget records. A product that makes its
  own model calls is charged what it reports, or its whole hold when it reports nothing.
- **Faults.** A trial that a fault stopped is tried again (`--retries`, default 1), and every attempt is kept.
- **Resuming.** Run the same command with the same `--out` again. Finished trials are not run or paid for twice.

## Read the results

```sh
parallax show runs/first
inspect view --log-dir runs/first
```

`show` prints each harness's tally and every trial that did not pass, with the checks it missed. `inspect view` opens the
full transcripts. The `.eval` files are the only record of a run, so keep the directory.

## Compare

```sh
parallax compare runs/first:hermes runs/first:null-claim
parallax compare runs/after runs/before
```

Each side is `DIR:HARNESS`, or `DIR` when its run had one harness. The two are refused when they were planned on
different task versions, repeats or time limits, or graded by different judges. A pass-rate difference is given only when
every planned trial has a verdict on both sides.

## In GitHub Actions

[`parallax.yml`](../.github/workflows/parallax.yml) runs one campaign on a fresh runner, started by hand with a budget. It
puts the tally in the job summary and keeps the logs as an artifact. Artifacts of a public repository are public.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | OK |
| 1 | A failed check, or a run where more than 10% of trials have no verdict |
| 2 | A usage error |
| 3 | The environment: Docker, a world, or OpenRouter |
