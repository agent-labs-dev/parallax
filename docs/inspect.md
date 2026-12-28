# Scheduling trials with Inspect AI

Install `inspect-ai` alongside Parallax in the Python environment that runs your
campaign. Select it with `parallax run --scheduler inspect` where the adapter is installed. The bundled workflow uses the local scheduler.
The adapter was tested with `inspect-ai==0.3.298`. Pass the scheduler
to an existing Python run with its usual tasks, harnesses, models and options.

```python
from parallax.inspect_ai import schedule
from parallax.runner import run

out = run(tasks, harnesses, models, opts, schedule=schedule)
```

Inside an event loop, use `await run_async(..., schedule=schedule)` from
`parallax.runner`. Run one campaign at a time in each process because Inspect
allows only one active `eval_async` call.

Inspect schedules one numbered sample per pending trial, up to the run's
concurrency limit. It uses `mockllm/model` without generating answers or
scoring. Parallax still runs the harness and judge, so their usual costs and
credential requirements apply. A trial exception or cancellation stops the
schedule and waits for active trials to clean up.

Read results from the Parallax output directory. The adapter disables Inspect
sample logging and removes its private temporary log directory on exit.
Inspect 0.3.298 can report that samples had errors when scoring and sample
logging are disabled, even when every callback succeeded. Use the Parallax
trial records for verdicts.
