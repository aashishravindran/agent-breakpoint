"""OpenTelemetry reader: agents and tools seen in an app's own traces, for any framework.

Agent frameworks that emit OpenTelemetry spans name them the same way (the GenAI conventions:
``gen_ai.operation.name`` is ``invoke_agent`` or ``execute_tool``). This only listens: spans say
what ran, not what else exists, so the steps are "observed", and it needs the app to have tracing
switched on. Steps an adapter already declared aren't repeated.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import ModuleType
from typing import Any

from agent_breakpoint.frameworks.recorder import Recorder

KINDS = {"invoke_agent": ("agents", "gen_ai.agent.name"), "execute_tool": ("tools", "gen_ai.tool.name")}


class OpenTelemetryAdapter:
    name = "OpenTelemetry"
    distribution = "opentelemetry-sdk"

    def hooks(self, rec: Recorder) -> dict[str, Callable[[ModuleType], None]]:
        def tracing(mod: ModuleType) -> None:
            class Listener(mod.SpanProcessor):  # type: ignore[misc,name-defined]
                def on_end(self, span: Any) -> None:
                    attrs = span.attributes or {}
                    graph, key = KINDS.get(str(attrs.get("gen_ai.operation.name")), ("", ""))
                    if graph and attrs.get(key):
                        rec.observed(graph, str(attrs[key]))

            original = mod.TracerProvider.__init__

            @functools.wraps(original)
            def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
                original(self, *args, **kwargs)
                self.add_span_processor(Listener())

            mod.TracerProvider.__init__ = __init__

        return {"opentelemetry.sdk.trace": tracing}
