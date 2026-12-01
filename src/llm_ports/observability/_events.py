"""Event hooks: where the call path and the adapters report what they could not raise.

A component that must never raise (the call path, a tracer, a prompt source) still has things to
report: a failed call, a grader that failed, a sink that refused. It hands each one to an
`EventHook`. Without a hook it writes to the stdlib logger the component names (`log_events`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

#: Event hook: `(logging level, event, fields)`.
EventHook = Callable[[int, str, Mapping[str, Any]], None]


def log_events(logger: str) -> EventHook:
    """Return an `EventHook` that writes each event to the stdlib logger named `logger`.

    The record is `"<event> <fields>"` at the event's level.
    """
    log = logging.getLogger(logger)

    def emit(level: int, event: str, fields: Mapping[str, Any]) -> None:
        log.log(level, "%s %s", event, dict(fields))

    return emit


#: The event a consumer callback that raised is reported as.
HOOK_FAILED = "llm_hook_failed"
_ERR_CAP = 200


def guarded_events(hook: EventHook | None, logger: str) -> EventHook:
    """Return an `EventHook` that never raises: `hook`, or `log_events(logger)` when it is None.

    When `hook` raises, the stdlib logger `logger` receives `llm_hook_failed` carrying the hook
    name, the error line and the event the hook dropped, so the event is not lost with the hook.

    Args:
        hook: The consumer's hook, or None.
        logger: The stdlib logger of the component that calls it.

    Returns:
        The guarded hook. Never raises.

    Invariants:
        - A working hook receives each event unchanged and nothing is logged.

    Rationale: ADR-0036.
    """
    fallback = log_events(logger)
    if hook is None:
        return fallback

    def emit(level: int, event: str, fields: Mapping[str, Any]) -> None:
        try:
            hook(level, event, fields)
        except Exception as exc:
            fallback(logging.WARNING, HOOK_FAILED, _failed_fields("on_event", exc, event=event, fields=dict(fields)))

    return emit


def hook_failed(emit: EventHook, hook: str, exc: Exception) -> None:
    """Report that the consumer callback `hook` raised `exc`, as `llm_hook_failed` through `emit`.

    `emit` should be guarded (`guarded_events`); this function adds no guard of its own.
    """
    emit(logging.WARNING, HOOK_FAILED, _failed_fields(hook, exc))


def _failed_fields(hook: str, exc: Exception, **more: Any) -> dict[str, Any]:
    return {"hook": hook, "error": f"{type(exc).__name__}: {exc}"[:_ERR_CAP], **more}


__all__ = ["HOOK_FAILED", "EventHook", "guarded_events", "hook_failed", "log_events"]
