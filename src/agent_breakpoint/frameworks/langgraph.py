"""LangGraph adapter (0.2 and 1.x), which also covers LangChain agents built on LangGraph.

* Steps and links come from the compiled graph itself, when ``StateGraph.compile()`` returns.
* State is tapped on the checkpointer and store *classes*, not on what ``compile()`` is given,
  because apps also read checkpoints directly, outside any graph.

An explicit ``tap(checkpointer)`` keeps working and is never counted twice.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable
from types import ModuleType
from typing import Any

from agent_breakpoint.frameworks.recorder import Recorder
from agent_breakpoint.taps.hooked import hook_class, hook_subclasses

HIDDEN = {"__start__", "__end__"}
SAVER_METHODS = ("get_tuple", "aget_tuple", "list", "alist", "put", "aput", "put_writes", "aput_writes")
STORE_METHODS = ("batch", "abatch")


def _tapped_saver(inner: Any, ctl: Any) -> Any:
    from agent_breakpoint.taps.langgraph import TappedCheckpointer

    return TappedCheckpointer(inner, ctl, "checkpointer")


def _tapped_store(inner: Any, ctl: Any) -> Any:
    from agent_breakpoint.taps.langgraph import TappedStore

    return TappedStore(inner, ctl, "store")


class LangGraphAdapter:
    name = "LangGraph"
    distribution = "langgraph"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        def savers(mod: ModuleType) -> None:
            for prefix in ("", "a"):
                rec.check(mod.BaseCheckpointSaver, f"{prefix}get_tuple", "config")
                rec.check(mod.BaseCheckpointSaver, f"{prefix}list", "config", "filter", "before", "limit")
                rec.check(mod.BaseCheckpointSaver, f"{prefix}put", "config", "checkpoint", "metadata",
                          "new_versions")
                rec.check(mod.BaseCheckpointSaver, f"{prefix}put_writes", "config", "writes", "task_id")
            hook_subclasses(mod.BaseCheckpointSaver,
                            lambda cls: hook_class(cls, SAVER_METHODS, _tapped_saver))

        def stores(mod: ModuleType) -> None:
            rec.check(mod.BaseStore, "batch", "ops")
            rec.check(mod.BaseStore, "abatch", "ops")
            hook_subclasses(mod.BaseStore, lambda cls: hook_class(cls, STORE_METHODS, _tapped_store))

        def graphs(mod: ModuleType) -> None:
            rec.check(mod.StateGraph, "compile", "checkpointer", "store")
            original = mod.StateGraph.compile

            @functools.wraps(original)
            def compile(self: Any, *args: Any, **kwargs: Any) -> Any:
                compiled = original(self, *args, **kwargs)
                try:
                    _observe(compiled, rec)
                except Exception as exc:  # the app still gets its graph
                    rec.problem(f"couldn't read a compiled graph: {exc!r}")
                return compiled

            mod.StateGraph.compile = compile

        return {"langgraph.checkpoint.base": savers, "langgraph.store.base": stores,
                "langgraph.graph.state": graphs}


def _observe(compiled: Any, rec: Recorder) -> None:
    steps = [n for n in compiled.nodes if n not in HIDDEN]
    links: list[tuple[str, str, bool]] = []
    try:
        links = [(e.source, e.target, bool(e.conditional)) for e in compiled.get_graph().edges]
    except Exception as exc:  # drawing can fail on graphs that run fine; steps still count
        rec.problem(f"couldn't read the graph's links: {exc!r}")
    gid = rec.declare(getattr(compiled, "name", None) or "graph", steps, links)
    unseen = []
    for step in steps:
        node = compiled.nodes[step]
        # The nested-graph lookup already ran while the node was built, so replacing what the
        # node calls doesn't hide subgraphs from LangGraph.
        if not hasattr(node, "bound"):
            unseen.append(step)
            continue
        node.bound = _visiting(node.bound, rec, gid, step)
        vars(node).pop("node", None)  # 1.x has already cached bound + writers; rebuild it
    if unseen:
        rec.problem(f"can't tell when these steps run: {', '.join(unseen)}")


def _visiting(bound: Any, rec: Recorder, gid: str, step: str) -> Any:
    """``bound`` (what a node runs), reporting visits. The builder's own object is left alone,
    because the same builder can be compiled again."""
    cls = _runnable_callable()
    if isinstance(bound, cls):
        bound = copy.copy(bound)
        if bound.func is not None:
            bound.func = rec.visiting(bound.func, gid, step)
        if bound.afunc is not None:
            bound.afunc = rec.visiting(bound.afunc, gid, step)
        return bound

    def run(state: Any, config=None) -> Any:  # a nested graph or any other runnable
        return rec.around(gid, step, bound.invoke, state, config)

    async def arun(state: Any, config=None) -> Any:
        return await rec.around(gid, step, bound.ainvoke, state, config)

    return cls(run, arun, name=step, trace=False, recurse=False)


def _runnable_callable() -> Any:
    try:
        from langgraph._internal._runnable import RunnableCallable  # type: ignore[import-not-found]
    except ImportError:
        from langgraph.utils.runnable import RunnableCallable  # type: ignore[import-not-found]
    return RunnableCallable
