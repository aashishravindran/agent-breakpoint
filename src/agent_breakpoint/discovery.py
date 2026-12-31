"""Discovery: one traced baseline run becomes the failure-point graph, every model, tool,
dependency and state boundary the agent actually touched, with call counts. The fault space is
that graph × the faults each boundary kind supports."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from agent_breakpoint.faults.base import BoundaryKind
from agent_breakpoint.trace import MAP_KINDS, Event, stable_hash

LISTING = "tools/list"  # an MCP server telling the agent which tools it has


@dataclass
class CallInfo:
    index: int
    session: int
    ts: float
    tags: list[str]
    req_hash: str | None


@dataclass
class FailurePoint:
    boundary: str
    kind: str
    calls: list[CallInfo] = field(default_factory=list)
    provider: str | None = None
    op: str | None = None
    destructive: bool = False
    schema_hash: str | None = None

    @property
    def count(self) -> int:
        return len(self.calls)

    @property
    def tags(self) -> set[str]:
        return {t for c in self.calls for t in c.tags}

    def fingerprint(self, upto: int | None = None) -> str:
        calls = self.calls if upto is None else [c for c in self.calls if c.index <= upto]
        return stable_hash({"b": self.boundary, "schema": self.schema_hash,
                            "reqs": [c.req_hash for c in calls]})


@dataclass
class FailurePointGraph:
    points: dict[str, FailurePoint] = field(default_factory=dict)
    edges: dict[str, dict[str, int]] = field(default_factory=dict)  # boundary -> next boundary -> n
    sessions: int = 1
    events: list[Event] = field(default_factory=list)
    # The agent's own steps. Kept apart: they contain the calls above rather than sit beside them.
    steps: dict[str, FailurePoint] = field(default_factory=dict)

    def point(self, boundary: str) -> FailurePoint | None:
        return self.points.get(boundary) or self.steps.get(boundary)

    def busiest(self, n: int | None) -> list[FailurePoint]:
        pts = sorted(self.points.values(), key=lambda p: (-p.count, p.boundary))
        return pts if n is None else [p for p in pts if p.op != LISTING][:n]

    def model_calls_before(self, ts: float) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for e in self.events:
            if e.kind == "model" and e.ts < ts:
                out[e.boundary] = max(out[e.boundary], e.call_index)
        return dict(out)

    def event_at(self, boundary: str, call_index: int, session: int | None = None) -> Event | None:
        for e in self.events:
            if e.boundary == boundary and e.call_index == call_index and (
                    session is None or e.session == session):
                return e
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "sessions": self.sessions,
            "points": [{**{k: v for k, v in asdict(p).items() if k != "calls"},
                        "count": p.count, "tags": sorted(p.tags)} for p in self.busiest(None)],
            "edges": self.edges,
        }


def _kind(e: Event) -> str:
    return e.kind


def _read_back(events: list[Event]) -> set[int]:
    """Writes whose effect the run looks at later: the only ones where a late effect can show.
    For state, a read of the same item. For tools, a call that was also made before the write."""
    def item(e: Event) -> tuple[Any, ...]:
        return (e.session, e.boundary.rpartition(".")[0], str(e.detail.get("key")),
                str(e.detail.get("thread_id")), str(e.detail.get("namespace")))

    out: set[int] = set()
    calls = [e for e in events if e.call_index > 0]
    for i, w in enumerate(calls):
        later = calls[i + 1:]
        if w.kind == BoundaryKind.STATE.value and w.op == "write":
            if any(r.op == "read" and r.kind == w.kind and item(r) == item(w) for r in later):
                out.add(id(w))
        elif w.kind == BoundaryKind.TOOL.value and w.destructive:
            server = w.boundary.rpartition(".")[0]
            before = {r.req_hash for r in calls[:i] if not r.destructive and r.boundary.startswith(server)}
            if any(r.req_hash in before and not r.destructive for r in later):
                out.add(id(w))
    return out


def build_graph(events: list[Event]) -> FailurePointGraph:
    steps = sorted((e for e in events if e.kind == BoundaryKind.STEP.value), key=lambda e: e.ts)
    events = [e for e in events if e.kind not in MAP_KINDS]
    g = FailurePointGraph(events=sorted(events, key=lambda e: e.ts))
    schemas: dict[str, str] = {}
    destructive: set[str] = set()
    for e in g.events:
        if e.op == "tools/list":
            server = e.boundary.split(":", 1)[1]
            for tool, h in (e.detail.get("schemas") or {}).items():
                schemas[f"tool:{server}.{tool}"] = h
            destructive |= {f"tool:{server}.{t}" for t in e.detail.get("destructive", [])}
            if e.detail.get("tools"):
                p = g.points.setdefault(e.boundary, FailurePoint(e.boundary, _kind(e), op=LISTING))
                p.calls.append(CallInfo(e.detail.get("listing", 1), e.session, e.ts, [],
                                        stable_hash(e.detail.get("schemas"))))
    read_back = _read_back(g.events)
    prev: str | None = None
    for e in g.events:
        if e.call_index <= 0:  # registrations and tool listings are not calls
            continue
        p = g.points.get(e.boundary)
        if p is None:
            op = e.op if e.kind in (BoundaryKind.STATE.value, BoundaryKind.DEPENDENCY.value) else None
            if e.kind == BoundaryKind.STATE.value:
                op = e.boundary.rsplit(".", 1)[-1]
            p = g.points[e.boundary] = FailurePoint(e.boundary, _kind(e), provider=e.provider, op=op)
        tags = [*e.tags, "read_back"] if id(e) in read_back else list(e.tags)
        p.calls.append(CallInfo(e.call_index, e.session, e.ts, tags, e.req_hash))
        p.destructive = p.destructive or e.destructive or e.boundary in destructive
        p.schema_hash = schemas.get(e.boundary, p.schema_hash)
        if prev is not None and prev != e.boundary:
            g.edges.setdefault(prev, {}).setdefault(e.boundary, 0)
            g.edges[prev][e.boundary] += 1
        prev = e.boundary
        g.sessions = max(g.sessions, e.session)
    for e in steps:
        p = g.steps.setdefault(e.boundary, FailurePoint(e.boundary, e.kind))
        p.calls.append(CallInfo(e.call_index, e.session, e.ts, list(e.tags), None))
        g.sessions = max(g.sessions, e.session)
    # Directories registered with tap(path) are failure points for between-session faults.
    for e in g.events:
        if e.op == "register" and e.boundary not in g.points:
            g.points[e.boundary] = FailurePoint(e.boundary, "state", op="dir")
    return g
