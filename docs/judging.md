# Judging and attribution

Parallax grades answers only through an **LLM judge panel**. The one check decided without it is a
[plain row count](authoring.md#checks), read from the world's rows.

## Grading

The panel reads the saved trial: the task and its turns, the world's state and calls, the answers, the
output of trusted verifier commands, the files, and the agent's own tool steps. It is asked two things in order:

1. **Was this a fair run?** A trial spoiled by its environment gets no verdict. A refusal, a mistake or a failure to
   finish is the agent's own, so it is graded.
2. **Is each check met?** Checks are requirements put to the judges in words. A regex, keyword or length written in one
   is never run against the answer. Prefer explicit rubric questions for new tasks.

Each judge gives a reason, then yes, no or null, in a strict JSON schema. A malformed reply is sent back once with what
was wrong with it. A check is decided only when every judge gives the same answer.

A null, a disagreement, a judge that cannot be reached in about ten minutes or missing evidence leaves the check undecided, and the trial
without a verdict. Evidence is sent whole: when it does not fit a judge's window, the host refuses it and the check stays
undecided. Images and other binary files are shown to the judges as a size and hash, not as pictures.

Every score records the panel and policy that gave it, and `parallax compare` refuses two sides graded by different
ones. It also records `same_vendor` when a judge and the agent's model come from one maker.

## Configuration

- `--judge` or `PARALLAX_JUDGE_MODELS` names the panel as OpenRouter ids. With neither it is `DEFAULT_MODEL` in
  `parallax/judge.py`, DeepSeek V4.1 Flash 1017. `OPENROUTER_API_KEY` pays for it, inside the run's budget.
- `PARALLAX_JUDGE_PROVIDERS` (comma-separated, in preference order) holds the panel to those hosts. Set it when some of
  a model's hosts ignore the reply schema. Unset, the panel skips the hosts in `IGNORED_HOSTS`, measured to drop evidence
  on long calls or to answer with an empty list.
- `parallax check` uses the same judges for the oracle, null controls and mutants, so it makes paid model calls.
  `parallax check --lint-only` runs offline.
- `inspect score LOG --action overwrite --overwrite` grades a saved log again without running the agent. It makes paid model calls
  that no run's budget holds.

A fault raised by the product, its container or the world leaves the trial without a verdict before any judge is asked.
Anything less certain, such as a missing answer or a trial its time limit stopped, is for the judges to attribute.

## Validation limits

No held-out human-labelled set has established how accurate the judges are. The offline tests use canned replies, so
they check the protocol and not the judges' opinions. Calibrate on held-out labels before publishing rankings.
