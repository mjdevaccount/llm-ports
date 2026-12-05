"""The pre-call lifecycle: coded handlers first, calibrated escalation, abstain, and learning.

One request kind's lifecycle, per request (`ladder.resolve`):

1. deterministic input checks, no model;
2. coded handlers (rules, a store of known answers), each with a declared confidence; one that is
   confident enough answers with zero model calls;
3. model rungs, cheapest first, each reply held to deterministic checks and a calibrated
   confidence bar; a reply below it escalates;
4. abstain when nothing clears its bar: no answer is returned, and that is the answer.

`Cascade` counts every resolution (`telemetry.Tally`), emits it, and lands it as data in the
`learn` ledger and example stores. The learning side (`promote`) distils rules from outcomes,
runs a candidate in shadow beside the model, and promotes it only when its held-out agreement's
exact lower bound clears a declared bar. `bounds` holds the exact binomial bounds and the
fixed-sequence threshold calibration; `telemetry.health` is the verdict an outside watcher reads.

Rationale: ADR-0060.
"""

from llm_ports.cascade import bounds, handlers, ladder, promote, runtime, telemetry
from llm_ports.cascade._types import (
    ROUTES,
    Answer,
    CouldNotLook,
    HandlerState,
    Looked,
    Resolution,
    Route,
    Stage,
    Step,
    StepStatus,
)
from llm_ports.cascade.bounds import Threshold, calibrate, lower_bound, upper_bound
from llm_ports.cascade.handlers import Coded, Handlers, StoredAnswers, TableRule, load_rule
from llm_ports.cascade.ladder import Lifecycle, Rung, resolve
from llm_ports.cascade.promote import Bar, Promotion, distill, load_rules
from llm_ports.cascade.runtime import Cascade
from llm_ports.cascade.telemetry import Tally, fold, health, rates, window

__all__ = [
    "ROUTES",
    "Answer",
    "Bar",
    "Cascade",
    "Coded",
    "CouldNotLook",
    "HandlerState",
    "Handlers",
    "Lifecycle",
    "Looked",
    "Promotion",
    "Resolution",
    "Route",
    "Rung",
    "Stage",
    "Step",
    "StepStatus",
    "StoredAnswers",
    "TableRule",
    "Tally",
    "Threshold",
    "bounds",
    "calibrate",
    "distill",
    "fold",
    "handlers",
    "health",
    "ladder",
    "load_rule",
    "load_rules",
    "lower_bound",
    "promote",
    "rates",
    "resolve",
    "runtime",
    "telemetry",
    "upper_bound",
    "window",
]
