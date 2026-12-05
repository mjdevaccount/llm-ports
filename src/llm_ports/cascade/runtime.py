"""`Cascade`: run a lifecycle, count every resolution, and land every decision and outcome as data.

Per request, `Cascade.run` resolves (`ladder.resolve`), counts (`Tally`), emits one event, and
records:

- one `RunLedger` row (kind `DECISION_KIND`, subject the lifecycle's name): `Resolution.as_dict`
  plus the answer's `label`, params `request_id` and `key`;
- in a `WritableExampleStore`: a model rung's accepted answer under `answers_topic` (source
  `model`, by the rung), and each shadow handler's answer under `shadow_topic` (source `judge`,
  by the handler), each with the request id as subject and the feature key in `ref["key"]`
  (absent when there is none).

`Cascade.outcome(request, value)` records what turned out to be right under `truth_topic`
(source `outcome` by default, or `human`). Those three topics are what `promote` and `distill`
read; a coded answer is not a label and is not written as one.

Events (`EventHook`, default the stdlib logger `llm_ports.cascade`): `llm_cascade_decided` per
request (DEBUG); `llm_cascade_could_not_look` per failed look, `llm_cascade_rung_unavailable` per
model rung that could not be served, and `llm_cascade_record_failed` per record that did not land
or lost its key or label because a key or label function raised (WARNING).

Invariants:
    - `run` never raises for a lifecycle callable, a ledger or a store; a record that did not
      land is counted (`record_failed`), emitted, and said on the resolution (`recorded`).
    - A decision is counted before it is recorded, so a dead ledger never hides a decision.

Rationale: ADR-0060.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, Literal

from llm_ports.cascade._types import Resolution
from llm_ports.cascade.handlers import Label
from llm_ports.cascade.ladder import Lifecycle, resolve
from llm_ports.cascade.telemetry import DECISION_KIND, Tally
from llm_ports.learn import Example, RunLedger, Source, WritableExampleStore, Written
from llm_ports.observability import EventHook, guarded_events

#: Events.
DECIDED = "llm_cascade_decided"
COULD_NOT_LOOK = "llm_cascade_could_not_look"
RECORD_FAILED = "llm_cascade_record_failed"
RUNG_UNAVAILABLE = "llm_cascade_rung_unavailable"
_LOGGER = "llm_ports.cascade"


def answers_topic(lifecycle: str) -> str:
    """Return the topic a lifecycle's accepted model answers are recorded under."""
    return f"{lifecycle}:answer"


def truth_topic(lifecycle: str) -> str:
    """Return the topic a lifecycle's outcomes (what was right) are recorded under."""
    return f"{lifecycle}:truth"


def shadow_topic(lifecycle: str, handler: str) -> str:
    """Return the topic one shadow handler's answers are recorded under."""
    return f"{lifecycle}:shadow:{handler}"


def default_label(value: object) -> Label | None:
    """Return `value` as a label: a string or number as is, anything else as sorted JSON.

    Returns:
        The label, or None when `value` is None or cannot be written as JSON. Never raises.
    """
    if value is None:
        return None
    if isinstance(value, str | int | float) and not isinstance(value, bool):
        return value
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Cascade[Req, T]:
    """One lifecycle at run time: its counters, its records and its events."""

    def __init__(
        self,
        lifecycle: Lifecycle[Req, T],
        *,
        ledger: RunLedger | None = None,
        examples: WritableExampleStore | None = None,
        on_event: EventHook | None = None,
        label: Callable[[Any], Label | None] = default_label,
        now: Callable[[], datetime] = _utcnow,
    ) -> None:
        """Bind a lifecycle to where its decisions land.

        Args:
            lifecycle: The lifecycle.
            ledger: Where one row per decision lands; None records none.
            examples: Where answers, shadow answers and outcomes land; None records none.
            on_event: The event hook; None logs to `llm_ports.cascade`.
            label: Turns an answer into a label (`default_label`).
            now: The clock that stamps each example; injectable for tests.
        """
        self.lifecycle: Lifecycle[Req, T] = lifecycle
        self.tally: Tally = Tally()
        self._ledger = ledger
        self._examples = examples
        self._emit = guarded_events(on_event, _LOGGER)
        self._label = label
        self._now = now

    def _key(self, request: Req) -> tuple[str | None, str]:
        """Return the key and "", or None and why it could not be computed."""
        if self.lifecycle.key is None:
            return None, ""
        try:
            got = self.lifecycle.key(request)
        except Exception as exc:  # recorded without a key, never a wrong one, and counted
            return None, f"key: {type(exc).__name__}: {exc}"
        return (None if got is None else str(got)), ""

    def _safe_label(self, value: object) -> tuple[Label | None, str]:
        """Return the value's label and "", or None and why the label function raised."""
        try:
            return self._label(value), ""
        except Exception as exc:  # recorded without a label, and counted
            return None, f"label: {type(exc).__name__}: {exc}"

    async def run(self, request: Req) -> Resolution[T]:
        """Resolve one request, count it, emit it and record it.

        Returns:
            The resolution, with `recorded` saying whether every record landed. Never raises.
        """
        res = await resolve(self.lifecycle, request)
        self.tally.count(res)
        name = self.lifecycle.name
        fields = {"lifecycle": name, "route": res.route, "by": res.by, "model_calls": res.model_calls}
        self._emit(logging.DEBUG, DECIDED, {**fields, "confidence": res.confidence, "request_id": res.request_id})
        for s in res.steps:
            if s.status == "could_not_look":
                self._emit(logging.WARNING, COULD_NOT_LOOK, {"lifecycle": name, "handler": s.name, "reason": s.reason})
            elif s.stage == "rung" and s.status == "unavailable":
                self._emit(logging.WARNING, RUNG_UNAVAILABLE, {"lifecycle": name, "rung": s.name, "reason": s.reason})
        if self._ledger is None and self._examples is None:
            return res
        return replace(res, recorded=await self._record(request, res))

    async def _record(self, request: Req, res: Resolution[T]) -> Literal["ok", "failed"]:
        key, key_failed = self._key(request)
        label, label_failed = self._safe_label(res.value) if res.answered else (None, "")
        failures = [f for f in (key_failed, label_failed) if f]
        if self._ledger is not None:
            metrics = {**res.as_dict(), "label": label}
            params = {"request_id": res.request_id, "key": key}
            failures += await self._land(
                "ledger",
                self._ledger.append(DECISION_KIND, subject=self.lifecycle.name, params=params, metrics=metrics),
            )
        if self._examples is not None:
            batch = self._batch(res, key, label, failures)
            if batch:
                failures += await self._land("examples", self._examples.put(batch))
        for where in failures:
            self._failed(where, res.request_id)
        return "failed" if failures else "ok"

    def _batch(self, res: Resolution[T], key: str | None, label: Label | None, failures: list[str]) -> list[Example]:
        name, at, ref = self.lifecycle.name, self._now(), ({"key": key} if key is not None else {})
        out: list[Example] = []
        if res.route == "model" and label is not None:
            out.append(Example(answers_topic(name), res.request_id, label, "model", res.by, at, ref=ref))
        for handler, value in res.shadow.items():
            shadow_label, why = self._safe_label(value)
            if why:
                failures.append(f"shadow {handler} {why}")
            if shadow_label is not None:
                out.append(
                    Example(shadow_topic(name, handler), res.request_id, shadow_label, "judge", handler, at, ref=ref)
                )
        return out

    @staticmethod
    async def _land(where: str, write: Any) -> list[str]:
        try:
            got: Written = await write
        except Exception as exc:  # a store that broke its never-raise contract is still counted
            return [f"{where}: {type(exc).__name__}: {exc}"]
        return [] if got.ok else [f"{where}: {got.outcome}: {got.reason}"]

    async def outcome(self, request: Req, value: object, *, source: Source = "outcome", by: str = "") -> Written:
        """Record what turned out to be right for `request`, under `truth_topic`.

        Args:
            request: The request, as it was run (its id and key are recomputed).
            value: The right answer.
            source: `outcome` (resolved mechanically) or `human`.
            by: Who or what settled it.

        Returns:
            The store's answer; a `request_fault` when there is no store, the request has no id,
            or the value has no label. Never raises.
        """
        if self._examples is None:
            return Written(0, "request_fault", "no example store to record the outcome in")
        try:
            rid = str(self.lifecycle.request_id(request))
        except Exception as exc:  # no id: the outcome could not be matched to its decision
            return Written(0, "request_fault", f"request_id raised: {type(exc).__name__}")
        label, label_failed = self._safe_label(value)
        key, key_failed = self._key(request)
        if label_failed or key_failed:  # a truth without its key or label grades nothing
            why = label_failed or key_failed
            self._failed(why, rid)
            return Written(0, "request_fault", why)
        if label is None:
            return Written(0, "request_fault", "the value has no label")
        ex = Example(
            truth_topic(self.lifecycle.name),
            rid,
            label,
            source,
            by,
            self._now(),
            ref=({"key": key} if key is not None else {}),
        )
        failed = await self._land("examples", self._examples.put([ex]))
        if failed:
            self._failed(failed[0], rid)
            return Written(0, "unavailable", failed[0])
        return Written(1, "ok")

    def _failed(self, where: str, request_id: str) -> None:
        """Count and emit one record that did not land (or lost its key or label)."""
        self.tally.bump("record_failed")
        self._emit(
            logging.WARNING,
            RECORD_FAILED,
            {"lifecycle": self.lifecycle.name, "where": where, "request_id": request_id},
        )


__all__ = [
    "COULD_NOT_LOOK",
    "DECIDED",
    "DECISION_KIND",
    "RECORD_FAILED",
    "RUNG_UNAVAILABLE",
    "Cascade",
    "answers_topic",
    "default_label",
    "shadow_topic",
    "truth_topic",
]
