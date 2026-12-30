# Adding a harness

A harness is the agent product under test: its loop, prompts, tools, memory and model routing. Parallax treats it as a
black box. It hands the product one turn at a time, reads back what the user was shown, and grades the world the product
acted on, never the product's own account of what it did.

## Built in

| Harness | What runs | Can attempt |
|---|---|---|
| `hermes` | [Hermes](https://github.com/NousResearch/hermes-agent), by its own CLI in a container with no network | world tools, files, shell, several turns, memory |
| `oracle` | The task's scripted solution | the same |
| `null-claim`, `null-refuse` | Two agents that do nothing: one claims success, the other asks a question | the same |

## The contract

A harness is a `Product` that a package names under the `parallax.harnesses` entry point. Install the package beside
Parallax and pass its name to `--harness`:

```toml
[project.entry-points."parallax.harnesses"]
my-agent = "my_package.harness:PRODUCT"
```

```python
from contextlib import asynccontextmanager

from inspect_ai.agent import AgentState, agent
from inspect_ai.model import ChatMessageAssistant, ModelOutput
from parallax.agents import Product
from parallax.world import hosting


@asynccontextmanager
async def my_agent(trial):
    trial.sign_in("someone@my-product.test")  # only when the product has a user of its own
    async with hosting.served(trial.world) as world, MyClient(world.url, world.token) as client:

        @agent
        def product():
            async def execute(state: AgentState, turn) -> AgentState:
                if turn.new_session:
                    await client.new_conversation()
                shown = await client.ask(state.messages[-1].text)
                state.messages.append(ChatMessageAssistant(content=shown))
                state.output = ModelOutput.from_content("my-agent", shown)
                return state

            return execute

        yield product()


PRODUCT = Product(my_agent)
```

If Inspect makes the model calls, set `Product(default_model="openrouter/vendor/name", open=my_agent)` to
the product's own default. Set `needs_model=True` for a product that requires a choice and has no default.
A product that makes its own calls receives `none/none` from Inspect unless the run specifies `--model`.
Bump `Product.version` when a harness change makes existing runs incompatible. Inspect records it as the task
version so that a resume cannot mix two configurations even if they use the same model.

Hermes uses the OpenRouter default from the pinned image. Its CLI receives the model name, a local provider
for Inspect's bridge and the simulated world's MCP server. The bridge uses non-streamed replies because streaming
drops sealed reasoning blocks that Hermes needs to associate with tool calls. Hermes chooses which tools to
show and which to discover as it works. In single-query mode it denies commands that require approval
when no one is available to answer.

`open` is entered once per trial and yields an [Inspect agent](https://inspect.aisi.org.uk/agents.html). The agent is
called once per turn.

- **The answer** that is graded is `state.output`: what the user was shown. Anything the product wrote on the way there
  belongs in `state.messages`.
- **Faults.** Raise when the product failed to run. The trial then has no verdict, is kept in the log and is tried again.
  An agent that gave up or answered badly has not faulted: return its answer.
- **Cleanup.** Release everything in the context manager's exit. It runs on success, failure and cancellation.
- **Sessions.** `turn.new_session` starts a fresh conversation for the same user. What the product remembers across one
  is what the `memory` capability measures.
- **Attachments.** `turn.attachments` names files already in the sandbox's `/workspace`. The message names them too.
- **Unattended turns.** `turn.origin` is `job` when a scheduled job starts the turn, and `turn.approval` is the answer to
  every approval card it raises. Report the cards with `store().set(parallax.scenario.APPROVALS, [...])`, as
  `parallax.models.ApprovalAnswer` fields: an empty list says there were none, and no list says you do not report them.

`Product` has two more fields. `compose` is a Compose file whose `default` service the product runs in and whose
`verify` service runs the task's command checks; without one there is no sandbox. `can` is what a task may ask of the
product, as `parallax.models.Capability` values. The default is the world's tools over several turns. A task that needs
more than any one harness in a run can do is run by none of them, and the run names it.

## Reaching the world

- **Inside Inspect's sandbox**, bridge `trial.tools` to the product's CLI with
  [`sandbox_agent_bridge`](https://inspect.aisi.org.uk/agent-bridge.html). [`hermes.py`](../parallax/agents/hermes.py)
  is a complete example.
- **Anywhere else**, `hosting.served(trial.world)` serves the world over MCP's streamable HTTP and yields its `url` and
  bearer `token`. `<url>/<service>` serves one service alone, as one app. The token opens this trial's world only, and
  stops working when the trial ends.

The world is served on `127.0.0.1`. When the product runs on another machine, open a tunnel first and say where it
leads. The world then listens on every address of this machine, each world behind its own token, and Parallax checks that
the public address reaches this run before it hands one out:

```sh
export PARALLAX_WORLD_PORT=17801 PARALLAX_WORLD_PUBLIC_URL=https://<tunnel-host>
```

## Cost

Model calls made through Inspect are held against the run's budget before they are sent. A product that calls models
itself makes them inside `with parallax.campaign.remote_spend() as bill:` and appends each amount in dollars to `bill`. A
product that reports nothing is charged everything its trial may still spend. A product's own report is not comparable with a measured cost.

## Product state

A product can save facts about its own state for a grading policy to read: `store().set(parallax.scenario.PRODUCT, {...})`.
They reach a judge only through a `GradingPolicy` that a `parallax.task_extensions` entry point registers.

| Entry point | Names |
|---|---|
| `parallax.harnesses` | a `parallax.agents.Product` |
| `parallax.suites` | a callable returning a suite's root directories |
| `parallax.task_extensions` | a `parallax.extensions.TaskExtension`: the model for `[metadata.<name>]` in `task.toml`, an optional load check, lane rules, and an optional grading policy |

## Before comparing it

Run the five `conformance` tasks beside a control, then read every transcript with `inspect view`. Each task tests one
thing the comparison relies on: calling a tool, continuing a conversation, remembering across sessions, reading and
editing files, and stopping when asked.

```sh
parallax run conformance --harness my-agent,null-claim --model openrouter/deepseek/deepseek-v4.1-flash-1017 \
  --budget 10 --reserve 1 --out runs/conformance
```
