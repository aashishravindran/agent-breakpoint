"""Tap a framework's state classes in place, so every instance is covered wherever it is used.

A hooked method hands the call to the usual tap wrapper. The wrapper calls the instance back
through ``Untapped``, which switches the hooks off for that call, so one operation is counted once
even when the class implements ``put`` with ``aput``, or calls ``super()``.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
from collections.abc import Callable, Iterable
from typing import Any

_INSIDE: contextvars.ContextVar[bool] = contextvars.ContextVar("agent_breakpoint_untapped", default=False)
_MARK = "__agent_breakpoint_hooked__"


class Untapped:
    """An object whose methods run with class hooks switched off."""

    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._obj, name)
        if not callable(value) or name.startswith("__"):
            return value
        if inspect.isasyncgenfunction(inspect.unwrap(value)):
            async def agen(*args: Any, **kwargs: Any) -> Any:
                # Collected inside the switch: it must not stay off while the caller runs.
                token = _INSIDE.set(True)
                try:
                    items = [x async for x in value(*args, **kwargs)]
                finally:
                    _INSIDE.reset(token)
                for x in items:
                    yield x
            return agen
        if inspect.iscoroutinefunction(inspect.unwrap(value)):
            async def acall(*args: Any, **kwargs: Any) -> Any:
                token = _INSIDE.set(True)
                try:
                    return await value(*args, **kwargs)
                finally:
                    _INSIDE.reset(token)
            return acall

        def call(*args: Any, **kwargs: Any) -> Any:
            token = _INSIDE.set(True)
            try:
                out = value(*args, **kwargs)
                return iter(list(out)) if inspect.isgenerator(out) else out
            finally:
                _INSIDE.reset(token)
        return call


def untapped(obj: Any) -> Any:
    return obj if isinstance(obj, Untapped) else Untapped(obj)


def hook_class(cls: type, methods: Iterable[str], wrap: Callable[[Any, Any], Any]) -> None:
    """Route the ``methods`` that ``cls`` itself defines through ``wrap(untapped instance, ctl)``."""
    if cls.__module__.startswith("agent_breakpoint."):
        return  # the tap wrappers subclass the same bases
    for name in methods:
        original = cls.__dict__.get(name)
        if inspect.isfunction(original) and not hasattr(original, _MARK):
            hooked = _hook(original, name, wrap)
            setattr(hooked, _MARK, True)
            setattr(cls, name, hooked)


def _hook(original: Callable[..., Any], name: str, wrap: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        from agent_breakpoint.taps import agent_controller

        ctl = None if _INSIDE.get() else agent_controller()
        if ctl is None:
            return original(self, *args, **kwargs)
        return getattr(wrap(untapped(self), ctl), name)(*args, **kwargs)

    if inspect.iscoroutinefunction(original):
        @functools.wraps(original)
        async def amethod(self: Any, *args: Any, **kwargs: Any) -> Any:
            return await method(self, *args, **kwargs)
        return amethod
    return method


def hook_subclasses(base: type, hook: Callable[[type], None]) -> None:
    """Apply ``hook`` to every subclass of ``base``, including ones defined later."""
    def walk(cls: type) -> None:
        for sub in cls.__subclasses__():
            hook(sub)
            walk(sub)

    walk(base)
    own = base.__dict__.get("__init_subclass__")

    def __init_subclass__(cls: type, **kwargs: Any) -> None:
        if own is not None:
            own.__func__(cls, **kwargs)
        else:
            super(base, cls).__init_subclass__(**kwargs)
        hook(cls)

    base.__init_subclass__ = classmethod(__init_subclass__)  # type: ignore[assignment]
