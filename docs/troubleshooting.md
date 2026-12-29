# Troubleshooting

The message printed just before the exit names the cause, and the [exit code](quickstart.md#exit-codes) says which kind it
is.

## The run stops before anything starts

- **`has no known price`**: a budget can hold only models OpenRouter lists. Name the model `openrouter/<provider>/<model>`.
- **`0 installed packages provide a harness named ...`**: install the package that names it into the same environment as
  Parallax. See [adding a harness](adapters.md).
- **Docker**: harnesses run in containers, so a Docker daemon with Compose must answer `docker info`.
- **A task is left out**: the run names each selected task it skips and why. A task is run by every harness or by none.

## A trial has no verdict

`parallax show DIR` gives the reason for each one, and `inspect view --log-dir DIR` opens its transcript.

- **It faulted.** The product, its container or the world raised an error. The trial is tried again (`--retries`), and
  running the same command with the same `--out` tries it once more.
- **Its reserve ran out.** `--reserve` must cover the worst case of the trial's next model call. Raise it, in a new `--out`.
- **It ran out of time.** `--deadline` is the run's limit, not the product's, so a trial it stops counts only when the
  judges find that what it did is fair evidence.
- **The judges did not settle a check.** They disagreed, could not tell, or gave no valid reply. See [judging](judging.md).
  Running the same command again does not ask them again; `inspect score` on the log does.

A run where more than 10% of trials have no verdict exits 1: it measured the environment, not the agent.

## Containers are left behind

An interrupted run removes its own containers. One killed outright cannot: `docker compose ls` names what it left, and
`inspect sandbox cleanup docker NAME` removes that one. Without a name the command removes every run's, live ones
included.

## `compare` gives no difference

A pass-rate difference needs a verdict for every planned trial on both sides. `compare` names the trials that lack one.
Two runs are refused when they were planned on different task versions, repeats or time limits, or graded by different
judges.

## A public world URL is refused

`PARALLAX_WORLD_PUBLIC_URL` must reach the port in `PARALLAX_WORLD_PORT` on this machine. The error gives the answer the
public address returned. A new tunnel can take a minute to resolve.

## Wrong Python

Parallax needs Python 3.13 or newer. `uv tool install` picks a matching interpreter; `uv python list` shows what is
available.
