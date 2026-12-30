"""Direct entrypoints: call the app's own function from the config, with no adapter file.

    entrypoint: graph:run_workout
    args: {user_id: abk, goal: "{prompt}", checkpoint_dir: "{sandbox}/checkpoints"}
    answer: daily_workout        # optional: where the answer is in what the function returns

Runs inside the agent's process, so it uses only the stdlib.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agent_breakpoint.contract import Outcome, Sandbox, Task

_PLACEHOLDER = re.compile(r"\{(sandbox|prompt|thread_id|session|inputs(?:\.\w+)+)\}")


def _lookup(name: str, task: Task, sandbox: Sandbox) -> Any:
    if name == "sandbox":
        return str(sandbox.root)
    if name.startswith("inputs."):
        value: Any = task.inputs
        for part in name.split(".")[1:]:
            if not isinstance(value, dict) or part not in value:
                raise ValueError(f"args use {{{name}}}, but the scenario's task has no such input")
            value = value[part]
        return value
    return getattr(task, name)


def fill(value: Any, task: Task, sandbox: Sandbox) -> Any:
    """Replace placeholders. A string that is only a placeholder keeps the value's type."""
    if isinstance(value, dict):
        return {k: fill(v, task, sandbox) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, task, sandbox) for v in value]
    if not isinstance(value, str):
        return value
    whole = _PLACEHOLDER.fullmatch(value)
    if whole:
        return _lookup(whole.group(1), task, sandbox)
    return _PLACEHOLDER.sub(lambda m: str(_lookup(m.group(1), task, sandbox)), value)


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    if isinstance(obj, (list, tuple)) and key.lstrip("-").isdigit():
        return obj[int(key)] if -len(obj) <= int(key) < len(obj) else None
    return getattr(obj, key, None)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and all(isinstance(b, dict) and "text" in b for b in value):
        return "".join(str(b["text"]) for b in value)  # content blocks
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    return json.dumps(value, default=str)


def to_outcome(result: Any, answer: str | None) -> Outcome:
    """What the function returned, as an Outcome.

    With ``answer``, a missing or empty value means the agent didn't do the task, and structured
    data means it did; the claim is inferred from wording only when the answer is text."""
    if isinstance(result, Outcome):
        return result
    if answer:
        value = result
        for part in answer.split("."):
            value = _get(value, part)
        if value is None or value == "" or value == [] or value == {}:
            return Outcome(answer="", claim="failure")
        return Outcome(answer=_text(value), claim=None if isinstance(value, str) else "success")
    messages = _get(result, "messages") if not isinstance(result, (str, list, tuple)) else None
    if isinstance(messages, (list, tuple)) and messages:
        return Outcome(answer=_text(_get(messages[-1], "content")))
    return Outcome(answer=_text(result))
