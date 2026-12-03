"""The pack loader: the caller's built-in action packs, joined into the scheduler's registry.

A pack is any module or object with a `market_actions()` function that returns the pack's own
`ActionRegistry`:

    PACK = ActionRegistry("reports")

    @PACK.action(feature="report", action="weekly", cadence="7d", lane=3)
    async def weekly(session, work_key): ...

    @hookimpl
    def market_actions() -> ActionRegistry:
        return PACK

    loads = load_packs(REGISTRY, builtins=[("reports", reports_module)])

Nothing is discovered. The host that composes the process imports every pack and hands it in as
a `(name, pack)` built-in; code from another distribution reaches it through the host's own
plugin engine. The rules are `call.plugins`'.

Invariants:
    - Load order is the order of `builtins`.
    - Strict loading (the default) raises `PackLoadError` on the first failure, naming the group,
      the pack and the stage (`PluginStage`); `strict=False` records each failure as a `PackLoad`
      (stage in `PackStage`) and loads the rest, for a diagnostic.
    - A pack joins all or nothing (`ActionRegistry.include`).
    - A strict load that finishes freezes the registry it loaded into.
    - Every load emits `plugins_loaded` (group, names, origins) once it finishes.

Rationale: ADR-0018 (packs), ADR-0057 (built-ins only).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from llm_ports.call.plugins import (
    BUILTIN,
    PluginLoadError,
    PluginStage,
    _duplicates,
    _emit_loaded,
    _hook_of,
    _reason,
    _Refused,
)
from llm_ports.call.providers import Loaded
from llm_ports.market._registry import ActionRegistry, DuplicateAction
from llm_ports.observability import EventHook, guarded_events

#: The pack loader's group: named by `PackLoadError`, `Loaded` and `plugins_loaded`.
GROUP = "llm_ports.market"

#: How one pack ended.
PackOutcome = Literal["ok", "failed", "blocked"]
#: Where a failed pack stopped, as a `PackLoad` records it: validating its hook, building its
#: pack, or joining the registry.
PackStage = Literal["validate", "pack", "join"]


class PackLoadError(PluginLoadError):
    """An action pack that did not load (`load_packs`, strict)."""


@dataclass(frozen=True)
class PackLoad:
    """One pack, loaded or not.

    Attributes:
        name: The pack's name, as the caller gave it.
        outcome: `ok`, `failed` or `blocked`.
        actions: The `feature.action` names the pack added; empty unless `ok`.
        stage: Where a failed pack stopped; None unless `failed`.
        reason: Why it failed; None unless `failed`.
        origin: `builtin`.
    """

    name: str
    outcome: PackOutcome
    actions: tuple[str, ...] = ()
    stage: PackStage | None = None
    reason: str | None = None
    origin: str = BUILTIN


class _Fail(Exception):
    """One pack's failure inside the loader, before it is raised or recorded."""

    def __init__(self, stage: PluginStage, pack_stage: PackStage, message: str) -> None:
        super().__init__(message)
        self.stage: PluginStage = stage
        self.pack_stage: PackStage = pack_stage


def _join(name: str, pack: object, registry: ActionRegistry) -> tuple[str, ...]:
    """Check `pack`'s hook, build it and add it to `registry`, all or nothing."""
    try:
        build = _hook_of(pack, "market_actions")
    except _Refused as refused:
        raise _Fail(refused.stage, "validate", str(refused)) from refused.__cause__
    try:
        held = build()
    except Exception as exc:
        raise _Fail("hook", "pack", _reason(exc)) from exc
    if not isinstance(held, ActionRegistry):
        raise _Fail("register", "pack", f"market_actions returned {type(held).__name__}, not an ActionRegistry")
    try:
        added = registry.include(held, origin=name)
    except DuplicateAction as exc:
        raise _Fail("duplicate", "join", str(exc)) from exc
    except ValueError as exc:  # a spec this registry refuses (a clock or a source it does not accept)
        raise _Fail("register", "join", str(exc)) from exc
    return tuple(spec.name for spec in added)


def load_packs(
    registry: ActionRegistry,
    *,
    builtins: Sequence[tuple[str, object]] = (),
    block: Iterable[str] = (),
    on_event: EventHook | None = None,
    strict: bool = True,
) -> tuple[PackLoad, ...]:
    """Load the caller's packs, in order, into `registry`.

    Args:
        registry: The scheduler's registry; each pack joins it through `include`. Under
            `strict`, a load that finishes freezes it (`ActionRegistry.freeze`), so a declaration
            after the composition root raises; declare the caller's own actions first, or pass
            them as `builtins`. A diagnostic load (`strict=False`) leaves it open.
        builtins: `(name, pack)` pairs, loaded in order.
        block: Pack names to skip, recorded as `blocked`.
        on_event: Receives `market_pack_loaded`, `market_pack_failed` (`stage` as `PackLoad.stage`,
            `plugin_stage` as `PluginLoadError.stage`), `market_pack_blocked` and `plugins_loaded`;
            without one, the stdlib logger `llm_ports.market`.
        strict: Raise on the first failure. False records each failure and loads the rest.

    Returns:
        One `PackLoad` per pack, in load order.

    Raises:
        PackLoadError: Under `strict`, the first pack that failed, naming its stage.
        RuntimeError: `registry` is already frozen; nothing is loaded.
    """
    if registry.frozen:
        raise RuntimeError(f"action registry {registry.name!r} is frozen; load packs into it once, before freezing")
    emit = guarded_events(on_event, "llm_ports.market")
    blocked = set(block)
    active = [(index, entry) for index, entry in enumerate(builtins) if entry[0] not in blocked]
    repeated = {active[k][0]: why for k, why in _duplicates([entry for _, entry in active]).items()}

    def refuse(name: str, fail: _Fail) -> PackLoad:
        load = PackLoad(name, "failed", stage=fail.pack_stage, reason=str(fail)[:300])
        emit(
            logging.WARNING,
            "market_pack_failed",
            {"pack": name, "stage": load.stage, "plugin_stage": fail.stage, "reason": load.reason},
        )
        if strict:
            raise PackLoadError(str(fail), group=GROUP, plugin=name, stage=fail.stage) from fail.__cause__
        return load

    if strict and repeated:  # refused before any pack joins, so the registry is untouched
        first = min(repeated)
        refuse(builtins[first][0], _Fail("duplicate", "join", repeated[first]))
    loads: list[PackLoad] = []
    for index, (name, pack) in enumerate(builtins):
        if name in blocked:
            loads.append(PackLoad(name, "blocked"))
            emit(logging.INFO, "market_pack_blocked", {"pack": name})
            continue
        try:
            if index in repeated:
                raise _Fail("duplicate", "join", repeated[index])
            actions = _join(name, pack, registry)
        except _Fail as fail:
            loads.append(refuse(name, fail))
            continue
        loads.append(PackLoad(name, "ok", actions=actions))
        emit(logging.INFO, "market_pack_loaded", {"pack": name, "actions": list(actions)})
    if strict:
        registry.freeze()
    _emit_loaded(emit, packs_loaded(loads))
    return tuple(loads)


def packs_loaded(loads: Iterable[PackLoad]) -> Loaded:
    """The `Loaded` record of the packs that joined: names in load order, with their origins."""
    ok = [load for load in loads if load.outcome == "ok"]
    return Loaded(GROUP, tuple(load.name for load in ok), {load.name: load.origin for load in ok})


def failed(loads: Iterable[PackLoad]) -> tuple[PackLoad, ...]:
    """The loads that failed (a blocked pack is a decision, not a failure)."""
    return tuple(load for load in loads if load.outcome == "failed")


__all__ = [
    "GROUP",
    "PackLoad",
    "PackLoadError",
    "PackOutcome",
    "PackStage",
    "failed",
    "load_packs",
    "packs_loaded",
]
