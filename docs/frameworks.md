# Framework adapters

The core knows only steps, links and boundaries, and never imports an agent framework. An adapter
tells it what a framework already knows: which steps exist, when one runs, and where state is saved.

LangGraph (0.2 and 1.x) is built in. It loads only if the app imports LangGraph.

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
                agent.plan = rec.visiting(agent.plan, gid, "plan")    # reports each call
            module.Agent.__init__ = __init__
        return {"my_framework.agent": on_agent}
```

Enable it in the config, next to the built-in ones:

```yaml
frameworks: [auto, "my_package.adapter:MyAdapter"]    # "off" disables all adapters
```

or register it under the `agent_breakpoint.frameworks` entry point group. Either way it must be
importable in the **agent's** environment, because that is where it runs.

## Rules

- **Never break the app.** An exception in a hook is caught and reported.
- **Never skip silently.** If something doesn't fit this version, call `rec.problem("...")`. It is
  shown as a warning in every report, even with `coverage: {on_low: ignore}`.
- **Read, don't rebuild.** Report the framework's own graph, so it can't differ from the real app.

`agent_breakpoint.taps.hooked` helps with state: `hook_class` taps a storage class in place, so
every instance is covered, and one operation is counted once even if its methods call each other.
