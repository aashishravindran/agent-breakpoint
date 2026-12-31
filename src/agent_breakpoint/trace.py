"""Trace events. Every proxy and tap appends JSON lines to its own file in the trial directory;
the harness merges them by timestamp.

What the harness did (which fault, whether it changed anything, what the real server did) is the
answer key. It goes to a separate ``labels-*.jsonl`` file, so a trace can be handed to anything
that is supposed to work a fault out for itself: ``read_trace(dir, labels=False)``."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Events that describe the agent's own graph. They aren't boundary calls: nothing is injected there,
# and grading and root-cause analysis don't look at them.
MAP_KINDS = ("graph", "step")
LABELS = ("faults", "no_effect", "cause", "canary")
LABEL_DETAILS = ("executed", "server_ok")


def stable_hash(obj: Any) -> str:
    if isinstance(obj, (bytes, bytearray)):
        data = bytes(obj)
    else:
        data = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(data).hexdigest()[:16]


@dataclass
class Event:
    boundary: str
    kind: str
    call_index: int
    component: str = ""
    session: int = 1
    ts: float = field(default_factory=time.time)
    op: str | None = None
    provider: str | None = None
    faults: list[str] = field(default_factory=list)
    status: str = "ok"  # ok | error | hang | drop | killed | replayed
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    tags: list[str] = field(default_factory=list)
    req_hash: str | None = None
    destructive: bool = False
    tool: str | None = None
    canary: str | None = None
    no_effect: list[str] = field(default_factory=list)  # the ``faults`` that changed nothing here
    cause: str | None = None  # the boundary whose fault shows up here, if it isn't this one
    detail: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, [], {}, "")
                or k in ("boundary", "kind", "call_index", "status", "session")}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Event:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


class TraceWriter:
    def __init__(self, directory: Path, component: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"trace-{component}-{os.getpid()}.jsonl"
        self.labels = directory / f"labels-{component}-{os.getpid()}.jsonl"
        self.component = component
        self._lock = threading.Lock()

    def write(self, event: Event) -> None:
        event.component = event.component or self.component
        data = event.to_json()
        labels = {k: data.pop(k) for k in LABELS if k in data}
        detail = data.get("detail", {})
        if known := {k: detail.pop(k) for k in LABEL_DETAILS if k in detail}:
            labels["detail"] = known
        with self._lock:
            if labels:  # first, so a process killed in between leaves no unlabelled event
                data["id"] = labels["id"] = uuid.uuid4().hex[:12]
                with self.labels.open("a") as fh:
                    fh.write(json.dumps(labels, default=str) + "\n")
            with self.path.open("a") as fh:
                fh.write(json.dumps(data, default=str) + "\n")


def _lines(directory: Path, pattern: str) -> list[dict[str, Any]]:
    out = []
    for p in sorted(directory.glob(pattern)):
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # empty, or torn by a killed process
    return out


def read_trace(directory: Path, labels: bool = True) -> list[Event]:
    """``labels=False``: only what could be seen from outside, with no sign of the injector."""
    known = {x["id"]: x for x in _lines(directory, "labels-*.jsonl")} if labels else {}
    events = []
    for data in _lines(directory, "trace-*.jsonl"):
        extra = dict(known.get(data.get("id"), {}))
        detail = {**data.get("detail", {}), **extra.pop("detail", {})}
        events.append(Event.from_json({**data, **extra, "detail": detail}))
    events.sort(key=lambda e: e.ts)
    return events
