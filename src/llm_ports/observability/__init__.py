"""Observation of port calls.

`observe`, `record`, the fan-out `TeeTracer`, the null sink, event hooks, the caller's context
variables, the pinned OpenTelemetry names (`observability.semconv`), the usage-ledger folds
(`observability.usage_ledger`), and what a running call is
doing before any tracer sees it (`InFlight`, `TurnClock`).
"""

from llm_ports.observability._context import (
    LIVE_SOURCE,
    UNKNOWN_CALLER,
    caller_hint,
    current_feature,
    current_prompt,
    current_session,
    current_source,
    llm_feature,
    llm_prompt,
    llm_session,
    llm_source,
)
from llm_ports.observability._events import HOOK_FAILED, EventHook, guarded_events, hook_failed, log_events
from llm_ports.observability._live import ELAPSED_DIGITS, InFlight, TurnClock
from llm_ports.observability._noop import NoopGeneration, NoopTracer
from llm_ports.observability._observation import (
    STATUS_MAX,
    UNMEASURED_KEY,
    Observation,
    PortObservation,
    observe,
    opt_int,
    record,
    record_tool,
)
from llm_ports.observability._tee import SINK_FAILED, TeeGeneration, TeeTracer

__all__ = [
    "ELAPSED_DIGITS",
    "HOOK_FAILED",
    "LIVE_SOURCE",
    "SINK_FAILED",
    "STATUS_MAX",
    "UNKNOWN_CALLER",
    "UNMEASURED_KEY",
    "EventHook",
    "InFlight",
    "NoopGeneration",
    "NoopTracer",
    "Observation",
    "PortObservation",
    "TeeGeneration",
    "TeeTracer",
    "TurnClock",
    "caller_hint",
    "current_feature",
    "current_prompt",
    "current_session",
    "current_source",
    "guarded_events",
    "hook_failed",
    "llm_feature",
    "llm_prompt",
    "llm_session",
    "llm_source",
    "log_events",
    "observe",
    "opt_int",
    "record",
    "record_tool",
]
