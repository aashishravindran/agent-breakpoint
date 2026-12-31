"""What an adapter reports: the graph a framework declares, the steps that run, and anything it
couldn't hook. Everything goes into the trial's trace as ``graph`` and ``step`` events."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from agent_breakpoint.trace import Event, stable_hash


class Recorder:
    def __init__(self, framework: str, distribution: str) -> None:
        self.framework = framework
        self.distribution = distribution
        self._attached = False
        self._declared: set[str] = set()
        # Steps whose own function reports each run -> the graph that is calling it now.
        self.wrapped: dict[str, str] = {}

    def _emit(self, op: str, detail: dict[str, Any], boundary: str = "", kind: str = "graph",
              index: int = 0) -> None:
        from agent_breakpoint.taps import agent_controller

        ctl = agent_controller()
        if ctl is not None:
            ctl.record(Event(boundary=boundary or f"graph:{self.framework}", kind=kind,
                             call_index=index, op=op, detail=detail))

    def attached(self) -> None:
        if self._attached:
            return
        self._attached = True
        try:
            v = version(self.distribution)
        except PackageNotFoundError:
            v = ""
        self._emit("attach", {"framework": self.framework, "version": v})

    def problem(self, message: str) -> None:
        """Something this version doesn't support; shown as a warning in every report."""
        self._emit("problem", {"framework": self.framework, "message": message})

    def check(self, owner: Any, name: str, *params: str) -> None:
        """Before wrapping ``owner.name``: is it still there, with the arguments our wrapper relies
        on? A framework can change either without anything failing on its own."""
        fn, label = getattr(owner, name, None), f"{getattr(owner, '__name__', owner)}.{name}"
        if fn is None:
            self.problem(f"{label} no longer exists, so some steps or state may be missing")
            return
        try:
            known = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return
        gone = [p for p in params if p not in known]
        if gone and not any(p.kind is p.VAR_KEYWORD for p in known.values()):
            self.problem(f"{label} no longer takes {', '.join(gone)}, so some steps or state may be missing")

    def declare(self, name: str, steps: Iterable[str], links: Iterable[tuple[str, str, bool]],
                tools: Iterable[str] = (), grows: bool = False) -> str:
        """Report a graph; returns its id. Building the same graph again reports nothing new.
        ``links`` are (from, to, conditional); ``tools`` are the steps the model calls as tools.
        With ``grows``, graphs of the same name are one graph, whose steps may be added later."""
        nodes, edges = sorted(set(steps)), sorted(set(links))
        content = stable_hash([self.framework, name, nodes, edges])[:8]
        gid = stable_hash([self.framework, name])[:8] if grows else content
        if content not in self._declared:
            self._declared.add(content)
            self._emit("declare", {"framework": self.framework, "graph": gid, "name": name,
                                   "steps": nodes, "links": [list(e) for e in edges],
                                   "tools": sorted(set(tools))})
        return gid

    def observed(self, group: str, step: str) -> None:
        """Something that ran but that nothing declared. ``group`` is ``agents`` or ``tools``."""
        self._emit("observed", {"group": group, "step": step})

    def _enter(self, graph: str, step: str, tags: tuple[str, ...]) -> Any:
        """Record that a step started (on entry, so one that crashes still counts as reached)."""
        from agent_breakpoint.taps import agent_controller

        ctl = agent_controller()
        if ctl is None:
            return None
        from agent_breakpoint.taps.steps import StepRun

        return StepRun(ctl, graph, step, tags)

    def visit(self, graph: str, step: str, stoppable: bool = True) -> None:
        """A step is starting. With ``stoppable``, this may raise or kill the process, so call it
        where the framework would let a failing step fail; otherwise it only takes note."""
        run = self._enter(graph, step, ("can_stop",) if stoppable else ())
        if run is not None:
            run.before()

    def around(self, graph: str, step: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """``fn(*args, **kwargs)`` as one run of ``step``. All step faults can be applied to it."""
        run = self._enter(graph, step, ("can_stop", "can_wrap"))
        return fn(*args, **kwargs) if run is None else run.call(fn, args, kwargs)

    def visiting(self, fn: Callable[..., Any], graph: str, step: str) -> Callable[..., Any]:
        """``fn``, with each call going through ``around``."""
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def arun(*args: Any, **kwargs: Any) -> Any:
                return await self.around(graph, step, fn, *args, **kwargs)
            return arun

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            return self.around(graph, step, fn, *args, **kwargs)
        return run


NAMED = "named"  # the graph id shared by all steps labelled with tap(fn, name="step:...")


def named_step(fn: Callable[..., Any], step: str) -> Callable[..., Any]:
    """``tap(fn, name="step:plan")``: a step the developer named, in any framework or none."""
    rec = Recorder("named steps", "agent-breakpoint")
    rec._emit("named", {"graph": NAMED, "step": step})
    return rec.visiting(fn, NAMED, step)
