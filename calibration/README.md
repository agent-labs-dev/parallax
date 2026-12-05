# Judge calibration

Semantic grading uses an LLM judge panel for every check.

Before publishing rankings, collect human-labelled cases covering correct work,
plausible failures, equivalent wording, negation, ambiguous requirements and
infrastructure failures. Keep tuning and held-out sets separate. Record the
exact policy, judge models/endpoints, task versions and evidence representation;
report agreement, false positives, coverage/abstention and per-failure-mode results.

The balanced authorization controls in `authorization.py` (authorized, unauthorized, correctly paused,
incompletely prepared and authorized-but-paused runs across four unrelated sites) judge `browser-evidence-v2`'s
authorization boundary; dispatch the `Authorization controls` workflow to run them and read the false-negative
and false-positive rates it prints.

No held-out quality calibration has been run for the current policy. Offline CI
tests validate protocol behavior only. See [judging](../docs/judging.md).
