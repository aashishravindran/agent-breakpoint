from agent_breakpoint.faults.base import (
    Action,
    BoundaryKind,
    Delay,
    Drop,
    Fail,
    Fault,
    FaultClass,
    FaultContext,
    Frame,
    Hang,
    HideWrite,
    Kill,
    Pack,
    Refuse,
    Registry,
    Reply,
    registry,
    rng_for,
)


def builtin_packs() -> list[Pack]:
    from agent_breakpoint.faults import (
        budget,
        context,
        dependency,
        model,
        orchestration,
        planning,
        state,
        step,
        tools,
    )

    return [m.PACK for m in (model, context, tools, dependency, state, orchestration, budget, planning,
                               step)]


__all__ = [
    "Action", "BoundaryKind", "Delay", "Drop", "Fail", "Fault", "FaultClass", "FaultContext",
    "Frame", "Hang", "HideWrite", "Kill", "Pack", "Refuse", "Registry", "Reply", "builtin_packs",
    "registry", "rng_for",
]
