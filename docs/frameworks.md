# Framework adapters

The core knows only steps, links and boundaries, and never imports an agent framework. An adapter
tells it what a framework already knows: which steps exist, when one runs, and where state is saved.

These are built in. Each loads only if the app imports the framework.

| Framework | Steps | State |
| --- | --- | --- |
| LangGraph 0.2, 1.x | Nodes and routes of every compiled graph. Not the functional API | Checkpointers, stores |
| OpenAI Agents SDK 0.14+ | Every agent constructed, its function tools and handoffs. Not hosted tools, realtime or voice | Sessions |
| Strands 1.14+ | Every agent and its tools; `Graph` and `Swarm` nodes and edges | File, S3 and custom session repositories. Not `SnapshotSessionManager` (warns) |
| Pydantic AI 1.0+ | Every agent and its function tools. An unnamed agent held only in a local variable is listed once it runs. Not `pydantic_graph` | None: apps keep the history, so `tap()` it |
| Claude Agent SDK 0.1.22+ | The subagents and in-process tools given in `ClaudeAgentOptions`. Built-in tools and subagents are observed | `session_store` |
| Anything that emits OpenTelemetry GenAI spans | Agents and tools that ran ("observed": no total) | None |

## Writing one

```python
class MyAdapter:
    name = "MyFramework"            # shown in reports
    distribution = "my-framework"   # the installed package, for its version

    def hooks(self, rec):
        """Module name -> callback, run right after the app first imports that module."""
        def on_agent(module):
            original = module.Agent.__init__
            def __init__(agent, *args, **kwargs):
                original(agent, *args, **kwargs)
                gid = rec.declare(agent.name, steps=["plan", "act"],
                                  links=[("plan", "act", False)])      # (from, to, conditional)
                agent.plan = rec.visiting(agent.plan, gid, "plan")    # reports and can break each call
            module.Agent.__init__ = __init__
        return {"my_framework.agent": on_agent}
```

Enable it in the config, next to the built-in ones:

```yaml
frameworks: [auto, "my_package.adapter:MyAdapter"]    # "off" disables all adapters
```

or register it under the `agent_breakpoint.frameworks` entry point group. Either way it must be
importable in the **agent's** environment, because that is where it runs.

## What can be broken

`rec.visiting(fn, gid, step)` puts the step's whole call in the harness's hands, so all four step
faults apply. If the framework only tells you that a step is starting, call `rec.visit(gid, step)`:
the step can then fail or crash before its work, but not after it, and can't run twice. If it has
already started, pass `stoppable=False` and it is only counted. The planner uses exactly this.

| Framework | All four step faults | Fail or crash before only | Only counted |
| --- | --- | --- | --- |
| LangGraph | Nodes | | |
| OpenAI Agents SDK | `@function_tool` tools | Agents, other local tools | |
| Strands | Tools, `Graph` and `Swarm` nodes | Agents | |
| Pydantic AI | Function tools | Agents | |
| Claude Agent SDK | In-process tools | | Subagents |
| None | `tap(fn, name="step:...")` | | |

## Rules

- **Check what you rely on.** Before wrapping a method, call `rec.check(owner, "method", "arg", ...)`. It
  reports a problem if the method is gone or no longer takes those arguments. That can't show whether the
  framework still *calls* it, so a framework whose steps never run in a finished run is reported too.
- **Never break the app.** An exception in a hook is caught and reported.
- **Never skip silently.** If something doesn't fit this version, call `rec.problem("...")`. It is
  shown as a warning in every report, even with `coverage: {on_low: ignore}`.
- **Read, don't rebuild.** Report the framework's own graph, so it can't differ from the real app.

`agent_breakpoint.taps.hooked` helps with state: `hook_class` taps a storage class in place, so
every instance is covered, and one operation is counted once even if its methods call each other.
