"""State faults for conversation histories: an ordered list of messages, appended to as the agent
works. Framework adapters use these for their session classes, whatever the message format."""

from __future__ import annotations

from typing import Any

from agent_breakpoint.faults.state import DriftRead, LoseWrite, StaleRead, TearWrite
from agent_breakpoint.taps.common import OpScope


def _role(message: Any) -> Any:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def fault_read(s: OpScope, messages: list[Any], role: Any = _role) -> list[Any]:
    """Stale: the last turns are missing. Drift: fields renamed, as if saved by older code."""
    stale = s.first(StaleRead)
    if stale and messages:
        turns = [i for i, m in enumerate(messages) if role(m) == "user"]
        cut = turns[-stale.versions_back] if len(turns) >= stale.versions_back else 0
        messages = messages[:cut]
    drift = s.first(DriftRead)
    if drift:
        messages = [{f"{k}{drift.suffix}": v for k, v in m.items()} if isinstance(m, dict) else m
                    for m in messages]
    return messages


def fault_write(s: OpScope, messages: list[Any]) -> list[Any]:
    """The messages that really get saved: none if the write is lost, some if it is torn."""
    if s.first(LoseWrite):
        return []
    torn = s.first(TearWrite)
    if torn and len(messages) == 1:
        return [_tear(messages[0], torn.fraction)]
    return messages[: int(len(messages) * torn.fraction)] if torn else messages


def _tear(message: Any, fraction: float) -> Any:
    """A message cut off part way through its content."""
    if not isinstance(message, dict):
        return message
    content = message.get("content")
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        text = content[0].get("text")
        if isinstance(text, str):
            return {**message, "content": [{**content[0], "text": text[: int(len(text) * fraction)]}]}
    if isinstance(content, (str, list)):
        return {**message, "content": content[: int(len(content) * fraction)]}
    return message
