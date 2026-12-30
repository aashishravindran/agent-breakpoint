"""One run of a step: record it, and apply the step faults planned for it."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from agent_breakpoint.faults.base import BoundaryKind, Fail, Kill
from agent_breakpoint.faults.step import KillAfter, RunTwice
from agent_breakpoint.trace import Event


class StepFailure(RuntimeError):
    """The error an injected ``step.error`` raises."""


class StepRun:
    def __init__(self, ctl: Any, graph: str, step: str, tags: tuple[str, ...]) -> None:
        self.ctl = ctl
        boundary = f"step:{step}"
        index = ctl.next_call(boundary)
        decisions = ctl.decide(boundary, BoundaryKind.STEP, index, op="enter", tags=tags)
        self.actions = [d.fault.before(d.ctx, {"step": step}) for d in decisions if d.fault.before]
        ctl.record(Event(boundary=boundary, kind="step", call_index=index, op="enter", tags=list(tags),
                         status="error" if self._has(Fail) or self._has(Kill) else "ok",
                         faults=[d.fault.id for d in decisions],
                         detail={"graph": graph, "step": step}))

    def _has(self, cls: type) -> Any:
        return next((a for a in self.actions if isinstance(a, cls)), None)

    def _kill(self) -> None:
        import os
        import signal
        import sys
        import time

        sys.stdout.flush()
        sys.stderr.flush()
        os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(5)

    def before(self) -> None:
        if self._has(Kill):
            self._kill()
        fail = self._has(Fail)
        if fail:
            raise StepFailure(str(fail.body))

    def call(self, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """``fn(*args, **kwargs)`` with the faults applied, whether it is sync, async or a generator."""
        if inspect.isasyncgenfunction(fn):
            return self._stream(fn, args, kwargs)
        self.before()
        out = fn(*args, **kwargs)
        if inspect.isasyncgen(out):
            return self._stream(fn, args, kwargs, out)
        if inspect.isawaitable(out):
            return self._finish(fn, args, kwargs, out)
        if self._has(RunTwice):
            out = fn(*args, **kwargs)
        if self._has(KillAfter):
            self._kill()
        return out

    async def _finish(self, fn: Any, args: Any, kwargs: Any, out: Any) -> Any:
        result = await out
        if self._has(RunTwice):
            result = await fn(*args, **kwargs)
        if self._has(KillAfter):
            self._kill()
        return result

    async def _stream(self, fn: Any, args: Any, kwargs: Any, out: Any = None) -> Any:
        if out is None:
            self.before()
            out = fn(*args, **kwargs)
        if self._has(RunTwice):
            async for _ in out:  # the first run's events are dropped; its side effects are not
                pass
            out = fn(*args, **kwargs)
        if not self._has(KillAfter):
            async for item in out:
                yield item
            return
        # One item behind: the caller may stop reading at the last one, so die before handing it over.
        held: list[Any] = []
        async for item in out:
            if held:
                yield held.pop()
            held.append(item)
        self._kill()
