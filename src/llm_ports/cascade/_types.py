"""The lifecycle's values: a coded answer, a look that failed, one step, and the resolution.

Invariants:
    - Every value is frozen; `Resolution.as_dict` is JSON-able when the answer's label is.
    - "Could not look" is its own value (`CouldNotLook`), never a decline and never an answer.

Rationale: ADR-0060.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

#: How one request was resolved. `coded`: a coded handler answered, no model was called.
#: `model`: a model rung's reply was accepted. `abstain`: nothing cleared its bar; no answer is
#: returned, and that is the answer. `invalid`: a deterministic input check refused the request
#: before anything else ran.
Route = Literal["coded", "model", "abstain", "invalid"]
ROUTES: tuple[Route, ...] = ("coded", "model", "abstain", "invalid")
#: Where a coded handler stands. `active` may answer; `shadow` runs beside the lifecycle, its
#: answer recorded for comparison and never returned.
HandlerState = Literal["active", "shadow"]
#: What one step of a resolution saw.
#:
#: - an input check (and the `request_id` function): `passed`, `failed`, `could_not_look` (it
#:   raised; the request is refused).
#: - a coded handler: `answered` (accepted), `declined` (does not apply), `below_bar`,
#:   `could_not_look` (its store, rule or code failed).
#: - a model rung: `accepted`, `below_bar`, `rejected` (not `ok`, a gate refused it, or a check
#:   failed), `unavailable` (the call could not be served: `gated`, `unavailable`, it raised, or
#:   it returned something that is not a `Generated`),
#:   `skipped` (the rung does not admit this request).
#: - a shadow handler: `answered`, `declined`, `could_not_look`.
StepStatus = Literal[
    "passed",
    "failed",
    "answered",
    "declined",
    "below_bar",
    "could_not_look",
    "accepted",
    "rejected",
    "unavailable",
    "skipped",
]
#: Which part of the lifecycle a step belongs to.
Stage = Literal["check", "handler", "rung", "shadow"]


@dataclass(frozen=True)
class Answer[T]:
    """A coded handler's answer.

    Attributes:
        value: The answer.
        confidence: This answer's calibrated probability of being right; None means the handler's
            declared confidence. The lifecycle reads the lower of the two.
        reason: One line saying which rule answered; "" when none is given.
    """

    value: T
    confidence: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class CouldNotLook:
    """A coded handler that could not look: its store was unreadable, or its code raised.

    Attributes:
        reason: One line naming what could not be read.

    Invariants:
        - Never read as an answer and never as "does not apply": the request goes on to the
          next handler or rung, and the step says `could_not_look`.
    """

    reason: str


#: What a coded handler returns: an answer, a failed look, or None when it does not apply.
type Looked[T] = Answer[T] | CouldNotLook | None


@dataclass(frozen=True)
class Step:
    """One thing the lifecycle consulted for one request, in order.

    Attributes:
        stage: `check`, `handler`, `rung` or `shadow`.
        name: The check, handler or rung name.
        status: What it saw (see `StepStatus`).
        confidence: The confidence read, when one was; None otherwise.
        reason: One line; "" when there is nothing to add.
    """

    stage: Stage
    name: str
    status: StepStatus
    confidence: float | None = None
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return the step as a JSON-able mapping."""
        return {
            "stage": self.stage,
            "name": self.name,
            "status": self.status,
            "confidence": self.confidence,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Resolution[T]:
    """How the lifecycle resolved one request.

    Attributes:
        route: `coded`, `model`, `abstain` or `invalid`.
        value: The answer; None exactly when `route` is `abstain` or `invalid`.
        by: The handler or rung that answered; "" when nothing did.
        confidence: The confidence the answer was accepted at; None when nothing was accepted.
        reason: One line: which rule or rung answered, or why nothing did.
        model_calls: Model rungs called (a skipped rung is not a call).
        steps: Every step, in order.
        shadow: Each shadow handler's answer, by handler name, for those that answered.
        request_id: The request's id (what outcomes are later recorded against).
        recorded: `ok` when every record landed, `failed` when one did not, `off` when the
            lifecycle has nowhere to record.

    Invariants:
        - `route == "coded"` implies `model_calls == 0`.
        - A shadow answer never becomes `value`.
    """

    route: Route
    value: T | None
    by: str
    confidence: float | None
    reason: str
    model_calls: int
    steps: tuple[Step, ...]
    request_id: str
    shadow: Mapping[str, Any] = field(default_factory=dict[str, Any])
    recorded: Literal["ok", "failed", "off"] = "off"

    @property
    def answered(self) -> bool:
        """True when the request got an answer (`coded` or `model`)."""
        return self.route in ("coded", "model")

    def as_dict(self) -> dict[str, Any]:
        """Return the resolution without its value, as a JSON-able mapping (a ledger row's metrics)."""
        return {
            "route": self.route,
            "by": self.by,
            "confidence": self.confidence,
            "reason": self.reason,
            "model_calls": self.model_calls,
            "request_id": self.request_id,
            "steps": [s.as_dict() for s in self.steps],
        }


__all__ = [
    "ROUTES",
    "Answer",
    "CouldNotLook",
    "HandlerState",
    "Looked",
    "Resolution",
    "Route",
    "Stage",
    "Step",
    "StepStatus",
]
