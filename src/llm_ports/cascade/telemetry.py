"""What the lifecycle counts, and a health verdict an outside watcher reads off the counts.

`Tally` counts every resolution by route, the model calls they cost, the rung calls that could not
be served, the looks that failed, the shadow answers and how often they matched the returned
answer, the records that did not land, and the promotions decided. `Tally.snapshot()` is a flat
mapping of counters (monotonic within a process) plus the process's `epoch`, the shape a metrics
endpoint or gauge exporter publishes.

`health(counts, ...)` turns a window of counts into a `learn.Verdict`: the no-model rate must
stay at or above a floor and the abstain rate at or below a ceiling (optionally, the unavailable
rate of model calls too), over at least `min_requests` requests. A watcher outside the process (a
scheduled check over a published snapshot, or over the decision rows in a `RunLedger`) runs it, so
a no-model rate that collapses (a store went dark, a rule was retired, an input check started
crashing) or an abstain rate that spikes (a rung is down, a threshold drifted) reads `fail`, and
too few requests reads `insufficient`, never `pass`.

Rates are over every request (`coded + model + abstain + invalid`): a request refused before
anything was asked was not answered without a model, so a check that refuses everything drives
the no-model rate to zero instead of hiding outside the rates.

Invariants:
    - Pure, apart from `Tally`'s own counters.
    - A rate with no requests under it is None, never 0; `window` across two processes (another
      `epoch`, or a counter that went backwards) is None, never a count.
    - Counting never raises, whatever the answers are (a comparison that raises is a disagreement).

Rationale: ADR-0060.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterable, Mapping
from typing import Any

from llm_ports.cascade._types import ROUTES, Resolution
from llm_ports.learn import LedgerRow, Verdict
from llm_ports.learn import gate as g

#: Every counter `Tally.snapshot` carries.
COUNTERS: tuple[str, ...] = (
    *ROUTES,
    "model_calls",
    "unavailable",
    "could_not_look",
    "shadow_answered",
    "shadow_agreed",
    "shadow_disagreed",
    "record_failed",
    "promoted",
    "promotion_refused",
)
#: The ledger run kind of a decision row (`Cascade` writes one per request).
DECISION_KIND = "cascade.decision"
#: The snapshot key naming the process a snapshot came from (not a counter).
EPOCH = "epoch"
#: The gate name `health` verdicts carry.
HEALTH_GATE = "cascade.health"


class Tally:
    """In-process counters for one lifecycle; read with `snapshot`."""

    def __init__(self) -> None:
        """Start every counter at zero, under a fresh `epoch`."""
        self._counts: dict[str, int] = dict.fromkeys(COUNTERS, 0)
        self.epoch: int = secrets.randbits(62)

    def bump(self, counter: str, by: int = 1) -> None:
        """Add `by` to `counter`.

        Raises:
            KeyError: `counter` is not one of `COUNTERS` (a typo would count nothing).
        """
        if counter not in self._counts:
            raise KeyError(counter)
        self._counts[counter] += by

    def count[T](self, res: Resolution[T]) -> None:
        """Count one resolution: its route, its calls, failed looks, unserved rungs and shadow answers."""
        self.bump(res.route)
        self.bump("model_calls", res.model_calls)
        self.bump("unavailable", sum(1 for s in res.steps if s.stage == "rung" and s.status == "unavailable"))
        self.bump("could_not_look", sum(1 for s in res.steps if s.status == "could_not_look"))
        self.bump("shadow_answered", len(res.shadow))
        if res.answered:
            agreed = sum(1 for v in res.shadow.values() if _same(v, res.value))
            self.bump("shadow_agreed", agreed)
            self.bump("shadow_disagreed", len(res.shadow) - agreed)

    def snapshot(self) -> dict[str, int]:
        """Return every counter, by name, and the process's `epoch` (a copy)."""
        return {**self._counts, EPOCH: self.epoch}


def _same(a: object, b: object) -> bool:
    """`a == b`, read as False when the comparison raises or is not a plain truth value."""
    try:
        return bool(a == b)
    except Exception:  # an answer whose equality raises (an array) is not a match
        return False


def window(now: Mapping[str, int], then: Mapping[str, int]) -> dict[str, int] | None:
    """Return the counts between two snapshots of one process.

    Returns:
        `now - then` per counter in `now` (a counter absent from `then` started at zero), or None
        when the snapshots come from two processes: their `epoch`s differ, or (for snapshots with
        no epoch) a counter went backwards.
    """
    if now.get(EPOCH) != then.get(EPOCH):
        return None
    out = {k: v - then.get(k, 0) for k, v in now.items() if k != EPOCH}
    return None if any(v < 0 for v in out.values()) else out


def fold(rows: Iterable[LedgerRow], *, lifecycle: str | None = None) -> dict[str, int]:
    """Return route counts and model calls from decision rows (kind `DECISION_KIND`).

    What a watcher with only the ledger reads: the rows of one window, folded into the counts
    `health` takes. A row of another kind, another lifecycle, or with no known route is skipped.

    Args:
        rows: Ledger rows, any kinds.
        lifecycle: Only this lifecycle's rows; None for all.

    Returns:
        A count per route, `model_calls`, and the `unavailable` and `could_not_look` steps.
        Never raises.
    """
    out = dict.fromkeys((*ROUTES, "model_calls", "unavailable", "could_not_look"), 0)
    for row in rows:
        route = row.metrics.get("route")
        if row.kind != DECISION_KIND or route not in ROUTES or (lifecycle is not None and row.subject != lifecycle):
            continue
        out[str(route)] += 1
        calls = row.metrics.get("model_calls")
        out["model_calls"] += calls if isinstance(calls, int) and not isinstance(calls, bool) else 0
        steps = row.metrics.get("steps")
        for step in steps if isinstance(steps, list) else []:
            status = step.get("status") if isinstance(step, Mapping) else None
            if status == "could_not_look":
                out["could_not_look"] += 1
            elif status == "unavailable" and step.get("stage") == "rung":
                out["unavailable"] += 1
    return out


def _count(counts: Mapping[str, Any], key: str) -> int | None:
    v = counts.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def rates(counts: Mapping[str, Any]) -> dict[str, float | None]:
    """Return the rates a watcher reads off one window of counts.

    Returns:
        `no_model_rate`, `model_rate`, `abstain_rate` and `invalid_rate` over every request (None
        for all four when there was none, or a route count is missing or not a whole number), and
        `unavailable_rate` over model calls (None when there were none or it was not counted).
        Never raises.
    """
    parts = [_count(counts, r) for r in ROUTES]
    nums = [p for p in parts if p is not None]
    calls, unavailable = _count(counts, "model_calls"), _count(counts, "unavailable")
    unserved = unavailable / calls if calls and unavailable is not None else None
    if len(nums) != len(parts) or sum(nums) == 0:
        none: dict[str, float | None] = dict.fromkeys(("no_model_rate", "model_rate", "abstain_rate", "invalid_rate"))
        return {**none, "unavailable_rate": unserved}
    coded, model, abstain, invalid = nums
    total = sum(nums)
    return {
        "no_model_rate": coded / total,
        "model_rate": model / total,
        "abstain_rate": abstain / total,
        "invalid_rate": invalid / total,
        "unavailable_rate": unserved,
    }


def health(
    counts: Mapping[str, Any] | None,
    *,
    subject: str = "",
    min_requests: int,
    min_no_model_rate: float,
    max_abstain_rate: float,
    max_unavailable_rate: float | None = None,
) -> Verdict:
    """Return whether one window of counts is healthy, as a `learn.Verdict`.

    Args:
        counts: A `Tally.snapshot`, a `window` of two, or a `fold` of decision rows; None (a
            window across two processes) could not be read.
        subject: The lifecycle's name.
        min_requests: The fewest requests a verdict may be read on (`floor`).
        min_no_model_rate: The no-model rate below which the lifecycle reads `fail`.
        max_abstain_rate: The abstain rate above which it reads `fail`.
        max_unavailable_rate: When set, the share of model calls that could not be served above
            which it reads `fail` (a dead rung hidden behind coded answers).

    Returns:
        `pass`, `fail`, `insufficient` (too few requests), or `could_not_run` (no counts).
        Never raises.
    """
    if counts is None:
        return g.could_not_run(HEALTH_GATE, "no counts for this window", subject=subject)
    r = rates(counts)
    requests = sum(n for k in ROUTES if (n := _count(counts, k)) is not None)
    clauses = [
        g.at_least("requests", requests, min_requests, role="floor"),
        g.at_least("no_model_rate", r["no_model_rate"], min_no_model_rate),
        g.at_most("abstain_rate", r["abstain_rate"], max_abstain_rate),
    ]
    if max_unavailable_rate is not None and r["unavailable_rate"] is not None:
        clauses.append(g.at_most("unavailable_rate", r["unavailable_rate"], max_unavailable_rate))
    return g.decide(HEALTH_GATE, clauses, subject=subject, unevaluated="insufficient")


__all__ = ["COUNTERS", "DECISION_KIND", "EPOCH", "HEALTH_GATE", "Tally", "fold", "health", "rates", "window"]
