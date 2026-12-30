"""Faults at a step of the agent: a graph node, an agent, a tool, or anything named with
``tap(fn, name="step:...")``. The same four work for every framework.

A step says what can be done to it. ``can_stop``: it can be stopped before it works. ``can_wrap``:
its whole call is in our hands, so it can also be interrupted after its work, or run again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_breakpoint.faults.base import (
    Action,
    BoundaryKind,
    Fail,
    Fault,
    FaultClass,
    FaultContext,
    Kill,
    Pack,
)


@dataclass
class KillAfter(Action):
    """Let the step do its work, then kill the process before anything records it."""


@dataclass
class RunTwice(Action):
    """Run the step again with the same input, and use the second result."""


def _fail(ctx: FaultContext, step: dict[str, Any]) -> Fail:
    return Fail(status=500, body="step failed (injected by agent-breakpoint)")


PACK = Pack(
    name="step",
    description="Faults at the agent's own steps",
    faults=[
        Fault("step.error", BoundaryKind.STEP, FaultClass.CRASH,
              "The step raises an error instead of doing its work", "Error handling between steps",
              before=_fail, requires=("can_stop",)),
        Fault("step.crash_before", BoundaryKind.STEP, FaultClass.CRASH,
              "Process killed as the step starts", "Resume equivalence",
              before=lambda c, s: Kill(), requires=("can_stop",)),
        Fault("step.crash_after", BoundaryKind.STEP, FaultClass.CRASH,
              "Process killed after the step's work, before it is recorded", "Exactly-once on resume",
              before=lambda c, s: KillAfter(), requires=("can_wrap",)),
        Fault("step.runs_twice", BoundaryKind.STEP, FaultClass.WRONG_VALUE,
              "The step runs twice with the same input", "Idempotent steps",
              before=lambda c, s: RunTwice(), requires=("can_wrap",)),
    ],
)
