"""The lifecycle and its escalation ladder: checks, coded handlers, model rungs, then abstain.

`resolve(lifecycle, request)` runs one request through, first match wins:

1. **Input checks** (no model). A check that names a problem refuses the request: route
   `invalid`. A check that raises fails closed (`invalid` too), and its step is `could_not_look`
   so it is counted as a failed look, not as a bad input.
2. **Shadow handlers** run on every request that passed the checks, whatever answers it, so a
   candidate is compared on all traffic and not only on what reached a model. Their answers are
   in `Resolution.shadow`; they never answer.
3. **Active coded handlers**, in order. One whose answer's confidence (the lower of the answer's
   and the handler's declared) is at least `coded_at` answers: route `coded`, zero model calls.
   A handler that cannot look is a step, never an answer.
4. **Model rungs**, cheapest first. A rung that does not admit the request is skipped. A reply
   that is not `ok`, fails a rung check, or scores below the rung's `accept_at` escalates to the
   next rung; a reply at or above it answers: route `model`.
5. **Abstain**: nothing cleared its bar. No value is returned, and that is the answer.

A rung's `confidence` is the consumer's calibrated probability that the reply is right (from
logprobs, agreement, a verifier); `bounds.calibrate` certifies the `accept_at` to read it at. An
unknown confidence (None, NaN) never clears a bar.

Invariants:
    - Never raises for a check, handler, rung or confidence function that raises: each is a
      step with its exception type and message.
    - Exactly one route per request; a shadow answer never becomes the value.

Rationale: ADR-0060.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from llm_ports.cascade._types import Answer, CouldNotLook, Resolution, Step
from llm_ports.cascade.handlers import Handlers, look
from llm_ports.ports import Generated

#: A deterministic input check: a problem line, or None when the request is fine.
type Check[Req] = Callable[[Req], str | None]
#: A deterministic check on a model reply's value: a problem line, or None when it passes.
type ReplyCheck[Req, T] = Callable[[Req, T], str | None]
#: Outcomes that mean the rung could not serve, not that the reply was wrong.
UNSERVED: frozenset[str] = frozenset({"gated", "unavailable"})
_REASON_MAX = 200


def _name(fn: object) -> str:
    return str(getattr(fn, "__name__", type(fn).__name__))


def _error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:_REASON_MAX]


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


@dataclass(frozen=True)
class Rung[Req, T]:
    """One model rung of the escalation ladder.

    Attributes:
        name: Unique within the lifecycle (the model or role it calls).
        call: Calls the model for the request; returns its `Generated`.
        confidence: The reply's calibrated probability of being right; None when unknown.
        accept_at: The confidence a reply must reach to be returned, in `[0, 1]`.
        admits: Whether this rung is adequate for the request at all (a coded rule: input size,
            kind); None admits every request.
        checks: Deterministic checks on the reply's value, run before its confidence is read.

    Raises:
        ValueError: An empty name or an `accept_at` outside `[0, 1]`.
    """

    name: str
    call: Callable[[Req], Awaitable[Generated[T]]]
    confidence: Callable[[Req, Generated[T]], float | None]
    accept_at: float
    admits: Callable[[Req], bool] | None = None
    checks: tuple[ReplyCheck[Req, T], ...] = ()

    def __post_init__(self) -> None:
        """Refuse a rung that could not be read."""
        if not self.name:
            raise ValueError("a rung needs a name")
        if _finite(self.accept_at) is None or not 0.0 <= self.accept_at <= 1.0:
            raise ValueError(f"{self.name}: accept_at must be in [0, 1], not {self.accept_at!r}")


@dataclass(frozen=True)
class Lifecycle[Req, T]:
    """One request kind's lifecycle: what is checked, who may answer, and at what confidence.

    Attributes:
        name: The lifecycle's name; its records are filed under it.
        request_id: The request's id, what an outcome is later recorded against.
        checks: Input checks, run first.
        handlers: The coded handlers (active and shadow).
        rungs: The model rungs, cheapest first.
        coded_at: The confidence a coded answer must reach, in `(0, 1]`.
        key: The request's feature key, recorded with each answer so `promote.distill` can group
            on it; None records no key.

    Raises:
        ValueError: An empty name, a `coded_at` outside `(0, 1]`, or two rungs with one name.
    """

    name: str
    request_id: Callable[[Req], str]
    checks: tuple[Check[Req], ...] = ()
    handlers: Handlers[Req, T] = field(default_factory=Handlers)
    rungs: tuple[Rung[Req, T], ...] = ()
    coded_at: float = 0.95
    key: Callable[[Req], str | None] | None = None

    def __post_init__(self) -> None:
        """Refuse a lifecycle that could not be read."""
        if not self.name:
            raise ValueError("a lifecycle needs a name")
        if _finite(self.coded_at) is None or not 0.0 < self.coded_at <= 1.0:
            raise ValueError(f"{self.name}: coded_at must be in (0, 1], not {self.coded_at!r}")
        names = [r.name for r in self.rungs]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate rung names {names}")


def _input_step[Req](check: Check[Req], request: Req) -> Step:
    """Run one input check. A check that raises could not look, and fails closed."""
    try:
        problem = check(request)
    except Exception as exc:  # a check that cannot run refuses the request, counted as a failed look
        return Step("check", _name(check), "could_not_look", reason=f"check raised: {_error(exc)}")
    if problem is not None:
        return Step("check", _name(check), "failed", reason=str(problem))
    return Step("check", _name(check), "passed")


async def _shadow[Req, T](life: Lifecycle[Req, T], request: Req, steps: list[Step]) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for h in life.handlers.shadow:
        got = await look(h, request)
        if isinstance(got, Answer):
            answers[h.name] = got.value
            steps.append(Step("shadow", h.name, "answered", h.confidence(got), got.reason))
        elif isinstance(got, CouldNotLook):
            steps.append(Step("shadow", h.name, "could_not_look", reason=got.reason))
        else:
            steps.append(Step("shadow", h.name, "declined"))
    return answers


async def _rung[Req, T](rung: Rung[Req, T], request: Req) -> tuple[Step, Generated[T] | None]:
    """Call one rung. Returns its step, and the reply when it was accepted."""
    try:
        res = await rung.call(request)
    except Exception as exc:  # a rung that raised could not serve
        return Step("rung", rung.name, "unavailable", reason=_error(exc)), None
    if not isinstance(res, Generated):  # a rung that broke its contract could not serve
        return Step("rung", rung.name, "unavailable", reason=f"returned {type(res).__name__}, not a Generated"), None
    if res.outcome in UNSERVED:
        return Step("rung", rung.name, "unavailable", reason=f"{res.outcome}: {res.reason}"), None
    if res.outcome != "ok" or res.value is None:
        return Step("rung", rung.name, "rejected", reason=f"{res.outcome}: {res.reason}"), None
    for check in rung.checks:
        try:
            problem = check(request, res.value)
        except Exception as exc:  # a reply check that cannot run fails closed
            problem = f"check raised: {_error(exc)}"
        if problem is not None:
            return Step("rung", rung.name, "rejected", reason=f"{_name(check)}: {problem}"), None
    try:
        conf = _finite(rung.confidence(request, res))
    except Exception as exc:  # an unscorable reply is unknown, and unknown never clears a bar
        return Step("rung", rung.name, "below_bar", reason=f"confidence raised: {_error(exc)}"), None
    if conf is None or conf < rung.accept_at:
        return Step("rung", rung.name, "below_bar", conf, f"below {rung.accept_at:g}"), None
    return Step("rung", rung.name, "accepted", conf), res


async def resolve[Req, T](life: Lifecycle[Req, T], request: Req) -> Resolution[T]:
    """Run one request through the lifecycle (the order is in the module docstring).

    Returns:
        The resolution. Never raises for a consumer callable that raises.
    """
    try:
        rid = str(life.request_id(request))
    except Exception as exc:  # no id means no record can be matched to an outcome later
        step = Step("check", "request_id", "could_not_look", reason=_error(exc))
        return Resolution("invalid", None, "", None, step.reason, 0, (step,), "")
    steps: list[Step] = []
    for check in life.checks:
        step = _input_step(check, request)
        steps.append(step)
        if step.status != "passed":
            return Resolution("invalid", None, "", None, f"{step.name}: {step.reason}", 0, tuple(steps), rid)
    shadow = await _shadow(life, request, steps)
    for h in life.handlers.active:
        got = await look(h, request)
        if isinstance(got, CouldNotLook):
            steps.append(Step("handler", h.name, "could_not_look", reason=got.reason))
        elif got is None:
            steps.append(Step("handler", h.name, "declined"))
        elif (conf := h.confidence(got)) is None or conf < life.coded_at:
            steps.append(Step("handler", h.name, "below_bar", conf, f"below {life.coded_at:g}"))
        else:
            steps.append(Step("handler", h.name, "answered", conf, got.reason))
            return Resolution("coded", got.value, h.name, conf, got.reason, 0, tuple(steps), rid, shadow)
    calls = 0
    for rung in life.rungs:
        if rung.admits is not None and not _admits(rung, request):
            steps.append(Step("rung", rung.name, "skipped"))
            continue
        calls += 1
        step, res = await _rung(rung, request)
        steps.append(step)
        if res is not None:
            return Resolution("model", res.value, rung.name, step.confidence, "", calls, tuple(steps), rid, shadow)
    return Resolution("abstain", None, "", None, _abstain_reason(steps), calls, tuple(steps), rid, shadow)


def _admits[Req, T](rung: Rung[Req, T], request: Req) -> bool:
    try:
        return bool(rung.admits(request)) if rung.admits is not None else True
    except Exception:  # an admission rule that cannot run does not admit
        return False


def _abstain_reason(steps: Sequence[Step]) -> str:
    tried = [s for s in steps if s.stage in ("handler", "rung")]
    if not tried:
        return "no handler or rung to ask"
    last = tried[-1]
    return f"nothing cleared its bar; last: {last.name} {last.status}{': ' + last.reason if last.reason else ''}"


__all__ = ["UNSERVED", "Check", "Lifecycle", "ReplyCheck", "Rung", "resolve"]
