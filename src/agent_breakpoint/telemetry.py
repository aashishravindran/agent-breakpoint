"""Optional OpenTelemetry export (``otel:`` in the config, with the ``otel`` extra).

* Outgoing proxied requests carry a W3C ``traceparent``. If the agent sent one, its trace is
  continued, so the agent's own spans and ours end up in one waterfall.
* Each run becomes ``gen_ai.*`` spans that say what the agent did and nothing about faults. The
  faults are separate ``chaos.fault`` spans from a second service, ``agent-breakpoint-injector``:
  same trace, easy to filter out, and off with ``fault_spans: false``.

Nothing here is imported unless it is switched on.
"""

from __future__ import annotations

import re
import secrets
from typing import Any

from agent_breakpoint.config import Otel
from agent_breakpoint.trace import MAP_KINDS, Event

_PARENT = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")
OPERATIONS = {"model": "chat", "tool": "execute_tool", "orchestration": "invoke_agent"}


class Telemetry:
    def __init__(self, settings: Otel, exporter: Any = None) -> None:
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

            if exporter is None:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                url = (settings.endpoint or "").rstrip("/")
                exporter = OTLPSpanExporter(endpoint=url if not url or url.endswith("/v1/traces")
                                            else f"{url}/v1/traces") if url else OTLPSpanExporter()
        except ImportError as exc:
            raise ValueError('`otel:` needs an extra: pip install "agent-breakpoint[otel]"') from exc

        class Ids(RandomIdGenerator):
            """Spans we have already announced in a ``traceparent`` must get that same id."""
            trace: int | None = None
            span: int | None = None

            def generate_trace_id(self) -> int:
                out, self.trace = self.trace, None
                return out or super().generate_trace_id()

            def generate_span_id(self) -> int:
                out, self.span = self.span, None
                return out or super().generate_span_id()

        self.settings = settings
        self.ids = Ids()
        self.providers = []
        for service in ("agent-breakpoint", "agent-breakpoint-injector"):
            provider = TracerProvider(resource=Resource.create({"service.name": service}),
                                      id_generator=self.ids)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            self.providers.append(provider)
        self.agent, self.injector = (p.get_tracer("agent_breakpoint") for p in self.providers)
        self.begin_trial()

    def begin_trial(self) -> None:
        self.trace, self.root = secrets.token_hex(16), secrets.token_hex(8)

    def outbound(self, headers: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
        """The headers with our ``traceparent``, and the ids of the span it stands for."""
        sent = next((v for k, v in headers.items() if k.lower() == "traceparent"), "")
        found = _PARENT.match(sent)
        trace, parent = found.groups() if found else (self.trace, self.root)
        span = {"trace": trace, "id": secrets.token_hex(8), "parent": parent}
        kept = {k: v for k, v in headers.items() if k.lower() != "traceparent"}
        return {**kept, "traceparent": f"00-{trace}-{span['id']}-01"}, span

    def _span(self, tracer: Any, name: str, start: float, end: float, attributes: dict[str, Any],
              trace: str, parent: str | None, span: str | None = None, error: bool = False) -> None:
        from opentelemetry import context
        from opentelemetry import trace as api

        ctx = context.Context()
        if parent:
            ctx = api.set_span_in_context(api.NonRecordingSpan(api.SpanContext(
                int(trace, 16), int(parent, 16), True, api.TraceFlags(1))), ctx)
        else:
            self.ids.trace = int(trace, 16)
        self.ids.span = int(span, 16) if span else None
        s = tracer.start_span(name, ctx, start_time=int(start * 1e9),
                              attributes={k: v for k, v in attributes.items() if v is not None})
        if error:
            s.set_status(api.StatusCode.ERROR)
        s.end(end_time=int(max(start, end) * 1e9))

    def export(self, scenario: str, started: float, ended: float, events: list[Event],
               activation: list[dict[str, Any]], cell: str | None, grade: str) -> None:
        self._span(self.agent, "agent run", started, ended, {"agent_breakpoint.scenario": scenario},
                   self.trace, None, self.root)
        for e in events:
            if e.kind in MAP_KINDS or e.call_index <= 0:
                continue
            op = OPERATIONS.get(e.kind)
            name = e.tool or e.boundary.partition(":")[2]
            known = e.detail.get("span") or {}
            self._span(self.agent, f"{op} {name}" if op else e.boundary, e.ts, e.ts + e.latency_ms / 1000, {
                "gen_ai.operation.name": op, "agent_breakpoint.boundary": e.boundary,
                "gen_ai.provider.name": e.provider if e.kind == "model" else None,
                "gen_ai.usage.input_tokens": e.tokens_in if e.kind == "model" else None,
                "gen_ai.usage.output_tokens": e.tokens_out if e.kind == "model" else None,
                "gen_ai.tool.name": e.tool, "gen_ai.agent.name": name if e.kind == "orchestration" else None,
            }, known.get("trace", self.trace), known.get("parent", self.root), known.get("id"),
                error=e.status in ("error", "hang", "drop", "killed"))
        if not self.settings.fault_spans:
            return
        for r in activation:
            at = r["activation_timestamp"] or started
            self._span(self.injector, "chaos.fault", at, at, {
                "chaos.fault.kind": r["fault_id"], "chaos.fault.target": r["target_surface"],
                "chaos.fault.activated": r["activated"], "chaos.fault.count": r["activation_count"],
                "chaos.fault.seed": r["fault_seed"], "agent_breakpoint.cell": cell,
                "agent_breakpoint.grade": grade}, self.trace, self.root)

    def close(self) -> None:
        for p in self.providers:  # they share an exporter: closing one closes it for both
            p.force_flush()
        for p in self.providers:
            p.shutdown()
