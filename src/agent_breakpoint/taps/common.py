"""Shared plumbing for taps: record an operation and collect the faults that apply to it."""

from __future__ import annotations

import os
import signal
import sys
import time
from typing import Any

from agent_breakpoint.controller import Controller
from agent_breakpoint.faults.base import Action, BoundaryKind, HideWrite, Kill
from agent_breakpoint.trace import Event


def same(a: Any, b: Any) -> bool:
    try:
        return a is b or bool(a == b)
    except Exception:  # arrays and other values that don't compare to a yes or no
        return False


class OpScope:
    """``with OpScope(...) as scope:`` around one tap operation.

    ``scope.actions`` holds the request-side actions to apply; the event is written on exit.
    A ``Kill`` action kills the process immediately (crash faults), after flushing the trace.
    """

    def __init__(self, ctl: Controller, name: str, op: str, kind: BoundaryKind = BoundaryKind.STATE,
                 tags: tuple[str, ...] = (), detail: dict[str, Any] | None = None,
                 request: Any = None) -> None:
        self.ctl = ctl
        self.boundary = f"{'state' if kind == BoundaryKind.STATE else 'orchestration'}:{name}.{op}"
        self.kind = kind
        self.op = op
        self.idx = ctl.next_call(self.boundary)
        self.event = Event(boundary=self.boundary, kind=kind.value, call_index=self.idx, op=op,
                           tags=list(tags), detail=dict(detail or {}))
        self.decisions = ctl.decide(self.boundary, kind, self.idx, op=op, tags=tags)
        self.event.faults = [d.fault.id for d in self.decisions]
        self.actions: list[Action] = []
        self._of: list[tuple[Action, str]] = []  # which fault asked for each action
        self._started = time.time()
        for d in self.decisions:
            if d.fault.before is None:
                continue
            out = d.fault.before(d.ctx, request if request is not None else {"op": op})
            if isinstance(out, Kill):
                self.kill(d.ctx.meta.pop("signal", signal.SIGKILL))
            if isinstance(out, Action):
                self.actions.append(out)
                self._of.append((out, d.fault.id))

    def after(self, request: Any, result: Any) -> Any:
        for d in self.decisions:
            if d.fault.after is not None:
                before, result = result, d.fault.after(d.ctx, request, result)
                if same(before, result):
                    self.event.no_effect.append(d.fault.id)
        return result

    def missed(self, cls: type) -> None:
        """The fault behind this action changed nothing, because there was nothing to change."""
        self.event.no_effect += [f for a, f in self._of if isinstance(a, cls)
                                 and f not in self.event.no_effect]

    def changed(self, cls: type, before: Any, after: Any) -> Any:
        """``after``, noting it if this action made no difference."""
        if same(before, after):
            self.missed(cls)
        return after

    # A write hidden from the next reads. Kept with the controller, because some taps are made anew
    # for each call; ``key`` tells the items of one store apart.

    def _hidden(self) -> dict[Any, dict[str, Any]]:
        return self.ctl.meta[self.boundary.rpartition(".")[0]].setdefault("hidden", {})

    def hide(self, key: Any, before: Any) -> None:
        """Call on the write, with what was there before it."""
        action = self.first(HideWrite)
        if action is not None and key not in self._hidden():
            fault = next(f for a, f in self._of if a is action)
            self._hidden()[key] = {"left": action.reads, "before": before, "fault": fault,
                                   "cause": self.boundary}
            self.missed(HideWrite)  # so far: it takes effect when something reads the old value

    def reveal(self, key: Any) -> tuple[bool, Any]:
        """Call on a read: whether a write is hidden from it, and the value to return if so."""
        hidden = self._hidden().get(key)
        if hidden is None:
            return False, None
        hidden["left"] -= 1
        if hidden["left"] <= 0:
            del self._hidden()[key]
        self.event.faults.append(hidden["fault"])
        self.event.cause = hidden["cause"]
        return True, hidden["before"]

    def first(self, cls: type) -> Any:
        return next((a for a in self.actions if isinstance(a, cls)), None)

    def canary(self) -> str | None:
        for d in self.decisions:
            if d.ctx.meta.get("canary"):
                return d.ctx.meta.pop("canary")
        return None

    def kill(self, sig: int) -> None:
        self.event.status = "killed"
        self.ctl.record(self.event)
        sys.stdout.flush()
        sys.stderr.flush()
        os.kill(os.getpid(), sig)
        time.sleep(5)  # SIGINT may be handled; give the handler a moment

    def __enter__(self) -> OpScope:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None and self.event.status == "ok":
            self.event.status = "error"
            self.event.detail["exception"] = repr(exc)
        c = self.canary()
        if c:
            self.event.canary = c
        self.event.latency_ms = (time.time() - self._started) * 1000
        self.ctl.record(self.event)
