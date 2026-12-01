"""The call paths: `generate`, `chat` and `stream`, their hooks, roles, per-call graders, output schemas, retry and skip.

Submodules: `consistency` (self-consistency: n seeds, a field-wise vote), `context` (budgets, trimming, the cache plan), `roles`, `models` (what a model can do, who serves it), `providers` (providers by name,
`build`), `graders`, `schema`, `resilience` (the retry and skip mechanics of a long run), and `tools` (one tool
call, the same on every agent runtime).
"""

from llm_ports.call import consistency, context, graders, models, providers, resilience, roles, schema, tools
from llm_ports.call._chat import TurnOptions, chat, chat_request_for, stream
from llm_ports.call._gate import GATES_DROPPED, GATES_FAILED, GATES_REASKED, GateProblem
from llm_ports.call._generate import (
    DEADLINE_GRACE_S,
    OUTPUT_TRACE_MAX,
    AdmitHook,
    Hooks,
    TraceHook,
    generate,
    json_output,
    request_for,
    require_ok,
    tracer_trace,
)

__all__ = [
    "DEADLINE_GRACE_S",
    "GATES_DROPPED",
    "GATES_FAILED",
    "GATES_REASKED",
    "OUTPUT_TRACE_MAX",
    "AdmitHook",
    "GateProblem",
    "Hooks",
    "TraceHook",
    "TurnOptions",
    "chat",
    "chat_request_for",
    "consistency",
    "context",
    "generate",
    "graders",
    "json_output",
    "models",
    "providers",
    "request_for",
    "require_ok",
    "resilience",
    "roles",
    "schema",
    "stream",
    "tools",
    "tracer_trace",
]
