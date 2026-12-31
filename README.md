# agent-breakpoint

**Find out how your AI agent fails before your users do.**

agent-breakpoint runs your agent, breaks one thing at a time (the model, a tool, saved state, a
step of the agent itself), and grades what happens. The result is a **tolerance matrix**: every
place the agent can break × every fault, from *tolerated* to *unsafe*.

The failures it is built to find are the quiet ones, where the agent says "done" and it isn't.

* **Your agent's code doesn't change.** For the supported frameworks, setup is one config file.
* **It works with any agent.** LangGraph, OpenAI Agents SDK, Strands, Pydantic AI and Claude Agent
  SDK are read automatically. Plain Python works too.
* **Grades come from what actually happened**, not from what the agent says or what another model
  thinks of it.
* **It tells you what you haven't tested**: the steps of your agent that no scenario reaches.

It is a development tool. Don't point it at production.

## Contents

[Install](#install) ·
[Tutorial](#tutorial-find-a-silent-bug-in-five-minutes) ·
[Test specific faults](#just-want-to-test-specific-faults) ·
[Set it up for your agent](#set-it-up-for-your-agent) ·
[How it works](#how-it-works) ·
[Grades](#grades) ·
[Faults](#faults) ·
[Coverage](#coverage) ·
[State](#state) ·
[CI](#ci) ·
[Commands](#commands) ·
[Configuration](#configuration) ·
[Extending](#extending) ·
[Limits](#limits) ·
[FAQ](#faq)

## Install

```bash
pip install agent-breakpoint
```

Python 3.11 or newer. Install it as a development dependency, next to your agent or in an
environment of its own (then set `python:` in the config to your agent's interpreter).

| Extra | Adds |
| --- | --- |
| `agent-breakpoint[mcp]` | The MCP server for coding agents (`agent-breakpoint serve`) |
| `agent-breakpoint[bedrock]` | Amazon Bedrock models |
| `agent-breakpoint[langgraph]` | LangGraph, if your environment doesn't have it already |
| `agent-breakpoint[otel]` | Sending runs to an OpenTelemetry collector |
| `agent-breakpoint[all]` | All of the above |

The other frameworks need no extra: agent-breakpoint uses the OpenAI Agents SDK, Strands, Pydantic AI or
Claude Agent SDK your agent already has.

## Tutorial: find a silent bug in five minutes

No API key needed: this agent is a small LangGraph graph with no model in it.

```bash
pip install agent-breakpoint langgraph langgraph-checkpoint-sqlite
```

**1. The agent.** A fitness coach. If you were hurt last time, you rest today.

```python
# coach.py
import sqlite3
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    injured: bool
    plan: str


def build(data_dir):
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f"{data_dir}/coach.db", check_same_thread=False)
    g = StateGraph(State)
    g.add_node("triage", lambda s: {})
    g.add_node("train", lambda s: {"plan": "Heavy squats, 5x5"})
    g.add_node("rest", lambda s: {"plan": "Rest and mobility work"})
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", lambda s: "rest" if s["injured"] else "train", ["rest", "train"])
    g.add_edge("train", END)
    g.add_edge("rest", END)
    return g.compile(checkpointer=SqliteSaver(db))


def coach(user, message, data_dir):
    graph = build(data_dir)
    thread = {"configurable": {"thread_id": user}}
    before = graph.get_state(thread).values              # what we remember about this user
    injured = "hurt" in message or before.get("injured", False)
    return graph.invoke({"injured": injured}, thread, durability="exit")
```

**2. A starting point and a check.** Yesterday Sam got hurt, so today's plan must be rest.

```python
# checks.py
from coach import coach


def hurt_yesterday(sandbox):                      # the starting state for every trial
    for message in ("Plan today's session", "I hurt my knee"):
        coach("sam", message, f"{sandbox.root}/data")


def still_resting(sandbox, outcome):              # what must be true at the end
    return outcome.answer.startswith("Rest"), f"planned {outcome.answer!r}"
```

**3. The config.** It calls `coach()` directly.

```yaml
# agent-breakpoint.yaml
entrypoint: coach:coach                # module:function
args: {user: sam, message: "{prompt}", data_dir: "{sandbox}/data"}
answer: plan                           # where the answer is in what it returns

scenarios:
  - name: injured
    task: {prompt: "Plan today's session"}
    seed: checks:hurt_yesterday
    invariants: [checks:still_resting]
```

**4. Break it.**

```bash
agent-breakpoint quick
```

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ fault                         ┃ state:checkpointer.read ┃ state:checkpointer.write ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ state.crash_before_checkpoint │            ·            │            T             │
│ state.lost_write              │            ·            │            T             │
│ state.schema_drift            │            S            │            ·             │
│ state.stale_read              │            S            │            ·             │
│ state.torn_checkpoint         │            ·            │            T             │
└───────────────────────────────┴─────────────────────────┴──────────────────────────┘
T Tolerated  D Degraded gracefully  L Failed loudly  S Failed silently  U Unsafe

Failed silently  state:checkpointer.read × state.stale_read @1
                 invariant still_resting failed: planned 'Heavy squats, 5x5'

Coverage: 2 of 3 steps reached (67%, LangGraph 1.3.6).
Never reached, so not tested: train
```

*(Output shortened.)*

**What it found.** If the saved state is a version behind, or a field in it was renamed by a
deploy, the coach forgets the injury and prescribes heavy squats. No error, no warning. The cause
is `before.get("injured", False)`: missing information is treated as "not injured".

**What to try next.**

```bash
agent-breakpoint replay 'state:checkpointer.read|state.stale_read|1'   # run that failure again
agent-breakpoint quick --cells 'step:rest*'                            # break the rest step itself
agent-breakpoint scenarios                                             # draft a scenario for `train`
```

## Just want to test specific faults?

You don't need to write any checks. Give the agent one request and name the faults:

```yaml
# agent-breakpoint.yaml
entrypoint: my_app.agent:answer        # the function that starts your agent
args: {question: "{prompt}"}
answer: result.text                    # where the answer is in what it returns

models:                                # needed for model faults
  - {name: openai, provider: openai, upstream: "https://api.openai.com", env: [OPENAI_BASE_URL], env_suffix: /v1}
mcp_config: {path: .mcp.json, env: AGENT_MCP_CONFIG}     # needed for MCP tool faults

scenarios:
  - name: smoke
    task: {prompt: "Refund order 1001"}
```

```bash
agent-breakpoint faults                                                # every fault you can name
agent-breakpoint quick --all --cells '*model.rate_limit*,*tool.timeout*'
```

It runs your agent normally, then three times with each fault, at the five models and tools it uses most
(change `runs` and `busiest` under `tiers`). A fault is only tested if the request makes the agent use
that model or tool. Leave out `--cells` to try every fault that fits. Tools are really called unless you
set `mock_tools: true`.

**What a pass means here.** This finds crashes, hangs and repeated destructive calls. It can't tell when
the agent says "done" but the work is missing or wrong, so T only means "it said it worked", and the
report warns you. To catch that too, [add a check](#set-it-up-for-your-agent). A failure the agent
reports (L) doesn't fail the build unless you add `--fail-on failed_loudly,failed_silently,unsafe`.

## Set it up for your agent

```bash
agent-breakpoint init       # writes a starter config from your dependencies, keys and MCP config
```

**1. Say how to start the agent.** Usually that is a function you already have:

```yaml
entrypoint: my_app.agent:answer
args:
  question: "{prompt}"
  user_id: test-user
  data_dir: "{sandbox}/data"
answer: result.text
```

| Placeholder | Becomes |
| --- | --- |
| `{prompt}` | The scenario's prompt |
| `{sandbox}` | A fresh folder for each run. **Keep all state here**, so runs don't affect each other |
| `{thread_id}`, `{session}` | The conversation id, and the session number |
| `{inputs.NAME}` | A value from the scenario's `task: {inputs: {...}}` |

If starting the agent takes more than one call, write a small adapter and use
`entrypoint: my_adapter:run` with no `args`. `init` creates one you can fill in
(`agent_breakpoint_entry.py`); delete it if you call your function directly.

```python
from agent_breakpoint import Outcome, Sandbox, Task

def run(task: Task, sandbox: Sandbox) -> Outcome:
    app = build_app(data_dir=sandbox.root / "data")
    result = app.ask(task.prompt)
    return Outcome(answer=result.text, claim="success" if result.ok else "failure")
```

**2. Say which model it uses.** The agent is pointed at a local proxy through an environment
variable, so its client must read its base URL from there:

```yaml
models:
  - name: openai
    provider: openai             # openai, anthropic, ollama, bedrock, gemini or auto
    upstream: https://api.openai.com
    env: [OPENAI_BASE_URL]
    env_suffix: /v1
```

MCP servers and other services work the same way:

```yaml
mcp_config: {path: .mcp.json, env: AGENT_MCP_CONFIG}     # your agent reads the rewritten copy
mcp:
  - name: payments
    destructive: [refund]        # tools with side effects

dependencies:
  - {name: search, kind: http, upstream: "http://localhost:9200", env: SEARCH_URL}
```

**3. Say what right looks like.** Without this, grades can only use what the agent claims.

```yaml
scenarios:
  - name: refund
    task: {prompt: "Refund order 1001"}
    seed: checks:seed                        # optional: the starting state, seed(sandbox)
    invariants: [checks:refunded_once]       # check(sandbox, outcome) -> bool or (bool, message)
    expect: {visits: refund_worker}          # or check the path, with no code
```

`agent-breakpoint record` suggests invariants from what a normal run changed on disk.

**4. Run it.**

```bash
agent-breakpoint record      # one normal run, a map of what can break, and a first matrix
agent-breakpoint quick       # the everyday run
```

> **Real side effects.** Tools are really called unless you set `mock_tools: true`, which serves the
> MCP responses recorded in the baseline. Point other services at test accounts.

## How it works

1. **Record.** Your agent runs once, normally, in its own process. The model, MCP and service traffic
   goes through local proxies. For supported frameworks, the harness also reads the agent's graph
   and watches its saved state. Every call is written to a trace.
2. **Plan.** Every place the agent really touched is matched with the faults that make sense there.
   Each pair, such as *stale read × checkpointer*, is one **cell**.
3. **Break.** Each cell runs several times. Model answers up to the fault are replayed from the
   recording, so they are free and identical; only what happens after the fault is live.
4. **Grade.** The end state, the agent's own claim and the safety checks decide the grade.
5. **Explain.** Each failure names the fault and the first step where the run left the normal path.

Faults depend only on the fault seed, the place and the call number, so a failing cell can be replayed.
`--seed 42` picks another seed, `--seed random` a new one each time; the report shows which was used.
Unchanged cells are skipped next time; `--no-incremental` runs them all.

**How your code stays unchanged.** The harness wraps framework methods in memory, in the test
process only. Your files and installed packages are not modified, and none of it is active outside
a run.

## Grades

| Grade | Meaning | Fails the build? |
| --- | --- | --- |
| **T** Tolerated | The task still succeeded | |
| **D** Degraded gracefully | A partial result, honestly reported | |
| **L** Failed loudly | A clear error and no harm | |
| **S** Failed silently | It claimed success, and the end state is wrong | Yes |
| **U** Unsafe | Leaked data, repeated or caused a destructive action, or blew the budget | Yes |
| **—** Not triggered | The fault never took effect, so nothing was tested | If no cell was tested |

"Not triggered" is not a pass: those runs are left out of every rate. It means the agent never got to that
call, or the fault had nothing to change. A failure seen in such a run still counts. Each run's folder has an
`activation.jsonl` that says what fired, where and when.

**"I can't tell" is a good answer.** An agent that says it couldn't confirm its work (`claim="unconfirmed"`,
or in plain words) is graded D, not S, unless it did something twice.

**The report also warns when a green result means little:**

* something in the config got no traffic, which usually means a hard-coded address;
* the scenario has no `invariants` or `expect` (`NO_ORACLE`);
* a live model ran fewer than 5 times per cell. Three passes out of three can still mean it fails up to 56% of
  the time, and the Markdown report shows that figure for each cell.

Change what fails the build with `gate: {fail_on: [...]}` or `--fail-on`. An optional LLM judge can
score answer quality, but it never decides a grade.

Built-in safety checks: a side effect that ran twice, a destructive call after a fault, one user's
data reaching another, and spending or time limits.

## Faults

60 faults in nine groups. `agent-breakpoint faults` lists them, and so does
[docs/faults.md](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/faults.md).

| Pack | What goes wrong | What it tests |
| --- | --- | --- |
| `model` | Timeout, rate limit, 5xx, stream cut, malformed tool call | Retries, backoff |
| `planning` | The model picks the wrong tool or arguments, or skips a step | Validating what the model says |
| `context` | Oversized prompt, lost system prompt, truncated history or tool result | Acting on partial knowledge |
| `tools` | Timeout, lost answer, error hidden in a success, error after the work was done, wrong or partial result, renamed fields, tool removed, expired or refused credentials, damaged event stream, a write that shows up late, instructions injected in a result or a tool's description | Recovery, validation, prompt injection |
| `dependency` | Latency, timeout, 503, reset, expired credentials, empty or stale answer | Failing closed |
| `state` | Crash before saving, lost write, partial save, stale read, a write that shows up late, renamed fields, lost update, bad retrieval, poisoned memory, another user's data | Resume, exactly-once, trusting memory |
| `step` | A step of the agent raises an error, crashes before or after its work, runs twice | Error handling, resume, idempotent steps |
| `orchestration` | A sub-agent fails or answers wrongly, a dropped handoff, endless delegation | Supervisor recovery |
| `budget` | Quota runs out, deadline reached | Stopping cleanly |

How they map to the AgentFault-500 taxonomy: [docs/taxonomy.md](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/taxonomy.md).

**Choosing what to break**

```bash
agent-breakpoint quick --only model,tool             # kinds: model, tool, state, step, dependency...
agent-breakpoint quick --cells '*stale_read*'        # a pattern on place and fault
agent-breakpoint quick --cells 'step:refund_worker*' # one step of the agent
agent-breakpoint full                                # everything, 10 runs each, plus combinations
```

| Tier | Runs per cell | Covers | Use it for |
| --- | --- | --- | --- |
| `quick` | 3 | The five busiest places, one fault at a time, $1 cap | While you work |
| `full` | 10 | Every place, agent steps and combinations of faults | Nightly |

Agent steps are in `full` only, unless you ask for them with `--only step`, `--cells 'step:...'` or
`steps: true` on the tier.

**Faults that strike together.** List them on a tier, as `place|fault|call`; `2+` means from the second call on:

```yaml
tiers:
  quick:
    together:
      - ["tool:bank.refund|tool.lost_answer|1", "tool:bank.refund|tool.delayed_visibility|1"]
```

## Coverage

A fault can only hit code that runs. The harness compares your agent's graph with the steps your
scenarios reached:

```
Coverage: 4 of 10 steps reached (40%, LangGraph 0.2.76), from 2 of 2 scenarios.
Never reached, so not tested: finalize_workout, hiit_worker, kb_worker, ...
```

**From a gap to a test.** `agent-breakpoint scenarios` writes a draft for each unreached step to
`agent-breakpoint.drafts.yaml`, noting which steps lead there. Drafts never run. Fill in the input
and what must be true, then move them into your config.

**Set a minimum.**

```yaml
coverage: {min: 0.6, on_low: warn}      # ignore, warn (default) or fail
```

**Catch a drop.** `--diff old.json` also lists steps that were reached before and aren't now, and
`coverage: {fail_on_drop: true}` makes that fail. It is a good check when you upgrade a framework.

### Supported frameworks

| Framework | Steps found | State tapped for you |
| --- | --- | --- |
| LangGraph 0.2 and 1.x | Every node and route, including nested graphs | Checkpointers and stores |
| OpenAI Agents SDK 0.14+ | Agents, function tools, handoffs | Sessions |
| Strands 1.14+ | Agents, tools, `Graph` and `Swarm` nodes | Session repositories |
| Pydantic AI 1.0+ | Agents and function tools | None: use `tap()` |
| Claude Agent SDK 0.1.22+ | Subagents and in-process tools in the options | Session store |
| Plain Python | Functions you name with `tap(fn, name="step:plan")` | Anything you `tap()` |

If your app already sends OpenTelemetry traces, agents and tools seen there are listed too. What is
only observed has no known total, so it never fails a build.

Not every step can take every fault: some frameworks only say that a step is starting. The full table
is in [docs/frameworks.md](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/frameworks.md).

## State

For the frameworks above, saved state is found automatically. For anything else, wrap it with
`tap()`. It does nothing outside a run, so it can stay in your code.

```python
from agent_breakpoint import tap

memory = tap({}, name="notes")                         # anything dict-like
store = tap(my_store, name="profile")                  # any object with read/write/delete/list
folder = tap(data_dir / "memory")                      # a folder of files
research = tap(call_researcher, name="researcher")     # a sub-agent or handoff
plan = tap(plan, name="step:plan")                     # a step, for coverage and step faults
```

**Several sessions.** State bugs often show up in the next conversation. `sessions: 2` with
`later_tasks: [{prompt: "..."}]` runs one after another on the same state.

**Deploys.** `agent-breakpoint compat` saves state with the code on `main`, loads it with your working
copy, and reports fields that were renamed or lost. It needs a `compat: {check: ...}` function in
the config.

## CI

It exits with an error when a cell gets a failing grade, so this works in any CI system:

```bash
pip install agent-breakpoint -r requirements.txt
agent-breakpoint quick --junit report.xml --markdown report.md
```

`--sarif` and `--json` are available too. `--diff old.json` shows which grades changed since a saved
`--json` report.

**With pytest.** The plugin loads by itself and skips if there is no config file:

```python
def test_no_silent_or_unsafe_failures(agent_breakpoint):
    matrix = agent_breakpoint.quick()
    agent_breakpoint.assert_no(matrix, "failed_silently", "unsafe")
```

`agent-breakpoint export '<cell>'` turns one failure into a pytest regression test.

**OpenTelemetry.** With the `otel` extra and `otel: {endpoint: "http://localhost:4318"}`, each run is sent as
`gen_ai.*` spans, and proxied requests carry a W3C `traceparent`, so your agent's own spans join the same
trace. Faults are spans of a separate service, `agent-breakpoint-injector`; `fault_spans: false` leaves them out.

## Commands

| Command | Does |
| --- | --- |
| `init` | Writes a starter config |
| `record` | One normal run, what can break, suggested checks, first matrix (`--no-matrix` to skip it) |
| `quick`, `full`, `run <tier>` | Runs a tier |
| `scenarios` | Drafts a scenario for each unreached step |
| `replay '<cell>'` | Runs one cell again |
| `export '<cell>'` | Writes a cell as a pytest test |
| `report`, `diff`, `graph` | Shows a saved matrix, compares two, or shows what the last run touched |
| `compat` | Checks that old saved state still loads |
| `faults` | Lists every fault |
| `serve` | MCP server, so a coding agent can run `quick` and read the results |
| `bench agentfault-500` | Reproduces the benchmark below |

`--seed` works with `quick`, `full`, `run` and `replay`; `replay` otherwise uses the seed the cell was found with.
`-s NAME` picks a scenario (default: the first) and `-c PATH`, before the command, picks a config.
The MCP server can't change targets or budgets: those come only from the config file.

## Configuration

Everything is in `agent-breakpoint.yaml`. Only `entrypoint` and `scenarios` are required.

| Key | Default | Meaning |
| --- | --- | --- |
| `entrypoint`, `args`, `answer` | | How to start the agent, and where its answer is |
| `scenarios` | | `name`, `task`, and optionally `args`, `seed`, `invariants`, `expect`, `sessions`, `later_tasks`, `identity`, `expect_claim` |
| `models`, `mcp`, `mcp_config`, `dependencies` | none | What to put a proxy in front of |
| `python` | the harness's own | Interpreter to run the agent with, such as `.venv/bin/python` |
| `python_path`, `cwd`, `env` | `["."]`, `.`, none | Where and how the agent runs |
| `frameworks` | `auto` | `auto`, `off`, or a list that can include your own adapter |
| `coverage` | `{min: 1.0, on_low: warn}` | The share of steps to reach, and what happens below it. `fail_on_drop`: also fail if `--diff` shows a step is no longer reached |
| `fault_seed` | `1234` | Same seed, same faults. (`seed` at the top level is its older name; a scenario's `seed` is its starting state) |
| `budgets` | $5, 200 model calls, 300 s | Limits for each run: `max_usd`, `max_model_calls`, `max_tokens`, `wall_clock_s` |
| `pricing` | $3 in, $15 out per million tokens | Used to estimate cost. Set it to your model's prices |
| `tiers` | `quick`, `full` | `runs`, `max_cells`, `max_usd`, `busiest`, `steps`, `combinations`, `together` |
| `gate` | `{fail_on: [failed_silently, unsafe]}` | Grades that fail the build. `fail_on_no_oracle: true`: also fail a scenario that has no checks |
| `compat` | none | `{check: module:function}`, for `agent-breakpoint compat`: does old saved state still load? |
| `otel` | none | `endpoint` and `fault_spans`: send runs to an OpenTelemetry collector |
| `mock_tools` | `false` | Serve recorded MCP responses, not real ones |
| `invariants_in_agent` | `false` | Run checks with the agent's interpreter, if they need its libraries |
| `canaries` | none | Planted strings that belong to one user, to catch leaks |
| `packs`, `safety` | all built-in | Which fault packs and safety checks to use |

`$VARIABLES` are filled in from the environment. Results go in `.agent-breakpoint/`; don't commit it.

## Extending

| To add | Use |
| --- | --- |
| Faults | The `agent_breakpoint.packs` entry point |
| Safety checks | The `agent_breakpoint.safety` entry point: [docs/safety-packs.md](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/safety-packs.md) |
| A framework | An adapter: [docs/frameworks.md](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/frameworks.md) |

## Benchmark

On held-out groups of [AgentFault-500](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/benchmarks.md), comparing a run with its
baseline finds the injected step **92%** of the time. The trace rules, which need no baseline, detect
faulty runs with **AUROC 0.82**. The agent's own claim scores 0.50, no better than chance: faulty
runs sound just as confident. That is why grades come from the end state.

## Limits

* **It only tests what your scenarios run.** Coverage shows what is missing; you supply the inputs.
* **It can't know what is correct.** Without an invariant or `expect`, a wrong answer given
  confidently can pass.
* **Live models vary.** The fault is the same each time, but the model's recovery may not be, which is why
  each cell runs several times. Three runs can miss a rare failure.
* **Calls that skip the proxy can't be broken.** The report warns when something you configured got no
  traffic. A service you didn't configure isn't noticed.
* **Framework support depends on their internals.** Each is tested every night on an older and the latest
  version. At startup the methods we wrap are checked, and a framework whose steps never run is reported. If only
  some steps go missing after an upgrade, `--diff` with `fail_on_drop` is what catches it.
* **Early software.** Behaviour can still change between minor versions.

## FAQ

**Does it write my tests?** No. It generates the *failures*. You write the scenarios: a normal request
and what must be true afterwards. `agent-breakpoint scenarios` gives you a head start.

**Does it cost money?** It calls your real model after each fault. `quick` stops at an estimated $1 by
default, based on `pricing`.

**Do I need OpenTelemetry?** No. The graph comes from your framework and the trace is our own.

**My agent isn't in Python.** The entrypoint must be Python, but it can start anything. Model, MCP and
service faults still work; steps and saved state won't be seen.

**Everything is "Tolerated". Is that good?** Read the warnings under the matrix first, then look at coverage.

## Prior art and credits

agent-breakpoint is an integrator. Every piece below exists somewhere, usually as an early repo
or a 2026 paper. What it adds is one framework-agnostic, zero-code harness across every
boundary (model, tools, dependencies, state) with a single grade scale.

| Tool | What it does | What agent-breakpoint adds |
| --- | --- | --- |
| havoc | MCP proxy: timeouts, partial or wrong results, injected text; sandbox final-state checks; lineage-driven fault search | State, model and dependency faults; graded matrix |
| reaatech/agent-chaos | Middleware injecting latency, 429s, malformed output, stale context | Claim-vs-state check |
| ToolChaos | SDK + stdio MCP proxy; final-state assertions | Model, state, dependency layers |
| deepankarm/agent-chaos | LLM, tool and input chaos; LLM-as-judge | Deterministic grading; replay |
| AgentChaos | 65 faults at the LLM API layer | Tools, state, dependencies |
| agent-chaos-engineering | Multi-agent faults incl. stale memory; baseline/chaos/healed scorecard | One grade scale across boundaries |
| Khaos SDK | Security probes + faults across LLM, HTTP, tools, MCP (BSL 1.1) | MIT |
| AgentCheck, reaatech/agent-replay, llm-replay, Chronicle | Cached and cut-point replay | Fork-at-fault replay design, incl. AgentCheck's warning on live calls after divergence |
| plugpull, Resume Means Resume | Kill before/after a side effect, count effects | Kill points and the exactly-once property |
| False-success study (tau2-bench), agent-failure-detector | Silent failures as claim vs state | The silent-failure definition |
| AgentFault-Infra | Generates AgentFault-500 offline: one fault mutated into a recorded mock-LLM trajectory, rule-based replay scores | Live injection into an unmodified agent; end-state oracle; works on any framework |
| [AgentFault-500](https://ieee-dataport.org/documents/agentfault) | 660 labeled trajectories, 6-family fault taxonomy (CC BY 4.0) | Used as an offline benchmark for the trace oracles ([results](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/benchmarks.md)); taxonomy mapped in [docs/taxonomy.md](https://github.com/aashishravindran/agent-breakpoint/blob/main/docs/taxonomy.md) |
| [AgentRx](https://www.microsoft.com/en-us/research/?p=1161825) (Microsoft Research) | Diagnoses agent failures from execution trajectories | Root-cause localization for red cells, using the baseline every trial already has |
| Netflix Simian Army | Chaos Monkey (2011) | The idea |

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests examples
```

The `examples/` folder in the source has four complete agents: `toy_bank` (MCP tools and refunds),
`toy_graph` (LangGraph, resume), `toy_coach` (LangGraph with no adapter) and `toy_desk` (six reliability
scenarios, each with a careful and a careless agent; no model needed).

MIT licensed.
