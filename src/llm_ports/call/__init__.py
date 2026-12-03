"""The call paths: `generate`, `chat`, `stream`, `grounded` (one call, then prune, render, belt) and `verified` (re-asked until a check passes), their hooks, roles, per-call graders, output schemas, retry and skip.

Submodules: `consistency` (self-consistency: n seeds, a field-wise vote), `context` (budgets, trimming, the cache plan), `roles`, `models` (what a model can do, who serves it), `providers` (providers by name,
`build`), `plugins` (provider kinds loaded from the caller's built-ins), `graders`, `schema`, `resilience` (the retry and skip mechanics of a long run), and `tools` (one tool
call, the same on every agent runtime).
"""

from llm_ports.call import consistency, context, graders, models, plugins, providers, resilience, roles, schema, tools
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
from llm_ports.call._grounded import (
    BELT_REASON,
    GROUNDED_REASON_MAX,
    GROUNDED_SCORES,
    CallPath,
    Check,
    Grounded,
    GroundedVerdict,
    Verified,
    VerifiedVerdict,
    grounded,
    settle,
    verified,
)

__all__ = [
    "BELT_REASON",
    "DEADLINE_GRACE_S",
    "GATES_DROPPED",
    "GATES_FAILED",
    "GATES_REASKED",
    "GROUNDED_REASON_MAX",
    "GROUNDED_SCORES",
    "OUTPUT_TRACE_MAX",
    "AdmitHook",
    "CallPath",
    "Check",
    "GateProblem",
    "Grounded",
    "GroundedVerdict",
    "Hooks",
    "TraceHook",
    "TurnOptions",
    "Verified",
    "VerifiedVerdict",
    "chat",
    "chat_request_for",
    "consistency",
    "context",
    "generate",
    "graders",
    "grounded",
    "json_output",
    "models",
    "plugins",
    "providers",
    "request_for",
    "require_ok",
    "resilience",
    "roles",
    "schema",
    "settle",
    "stream",
    "tools",
    "tracer_trace",
    "verified",
]
