"""Did the fault really happen? A run where it didn't can't count as tolerated.

A planned fault can miss in two ways: the run never makes the call it was aimed at, or the call is
made and there is nothing to change (renaming fields in a value that has none). Every proxy and tap
notes both in the trace, and this turns the notes into one record per planned fault.
"""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agent_breakpoint.controller import FaultSpec
from agent_breakpoint.grades import Grade
from agent_breakpoint.trace import Event


def ledger(specs: Iterable[FaultSpec], events: list[Event], seed: int) -> list[dict[str, Any]]:
    out = []
    for spec in specs:
        reached = [e for e in events if spec.fault in e.faults
                   and fnmatch.fnmatchcase(e.cause or e.boundary, spec.boundary)]
        fired = [e for e in reached if spec.fault not in e.no_effect]
        out.append({"fault_id": spec.fault, "target_surface": spec.boundary, "at_call": spec.at_call,
                    "activated": bool(fired), "activation_count": len(fired),
                    "activation_timestamp": fired[0].ts if fired else None,
                    "reached": len(reached), "fault_seed": seed})
    return out


def write(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def missed(records: list[dict[str, Any]]) -> list[str]:
    """Why each fault that didn't take effect didn't, in words."""
    out = []
    for r in records:
        if r["activated"]:
            continue
        what = f"{r['fault_id']} at {r['target_surface']}"
        if r["reached"]:
            out.append(f"{what} had nothing to change")
        else:
            call = f"call {r['at_call']}" if r["at_call"] else "it"
            out.append(f"{what} never fired: the run didn't get to {call}")
    return out


def adjust(grade: Grade, reasons: list[str], records: list[dict[str, Any]]) -> tuple[Grade, list[str]]:
    """The grade once activation is known. A silent or unsafe failure stands even if the fault
    missed: the agent did that by itself, and hiding it would be another false green."""
    why = missed(records)
    if not why:
        return grade, reasons
    if grade in (Grade.FAILED_SILENTLY, Grade.UNSAFE):
        return grade, [*reasons, *(f"{w}; this failure happened without it" for w in why)]
    return Grade.NOT_TRIGGERED, [*why, *reasons]
