"""What the lifecycle counts, and a health verdict an outside watcher reads off the counts.

`Tally` counts every resolution by route, the model calls they cost, the looks that failed, the
shadow answers and how often they matched the returned answer, the records that did not land, and
the promotions decided. `Tally.snapshot()` is a flat mapping of counters (monotonic within a
process), the shape a metrics endpoint or gauge exporter publishes.

`health(counts, ...)` turns a window of counts into a `learn.Verdict`: the no-model rate must
stay at or above a floor and the abstain rate at or below a ceiling, over at least `min_decided`
requests. A watcher outside the process (a scheduled check over a published snapshot, or over the
decision rows in a `RunLedger`) runs it, so a no-model rate that collapses (a store went dark, a
rule was retired) or an abstain rate that spikes (a rung is down, a threshold drifted) reads
`fail`, and too few requests reads `insufficient`, never `pass`.

Rates are over requests that reached a decision (`coded + model + abstain`); an `invalid` request
was refused before anything was asked, and is counted on its own.

Invariants:
    - Pure, apart from `Tally`'s own counters.
    - A rate with no requests under it is None, never 0; `window` over a counter that went
      backwards (a restarted process) is None, never a negative count.

Rationale: ADR-0060.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from llm_ports.cascade._types import ROUTES, Resolution
from llm_ports.learn import LedgerRow, Verdict
from llm_ports.learn import gate as g

#: Every counter `Tally.snapshot` carries.
COUNTERS: tuple[str, ...] = (
    *ROUTES,
    "model_calls",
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
#: The gate name `health` verdicts carry.
HEALTH_GATE = "cascade.health"


class Tally:
    """In-process counters for one lifecycle; read with `snapshot`."""

    def __init__(self) -> None:
        """Start every counter at zero."""
        self._counts: dict[str, int] = dict.fromkeys(COUNTERS, 0)

    def bump(self, counter: str, by: int = 1) -> None:
        """Add `by` to `counter`.

        Raises:
            KeyError: `counter` is not one of `COUNTERS` (a typo would count nothing).
        """
        if counter not in self._counts:
            raise KeyError(counter)
        self._counts[counter] += by

    def count[T](self, res: Resolution[T]) -> None:
        """Count one resolution: its route, its model calls, failed looks and shadow answers."""
        self.bump(res.route)
        self.bump("model_calls", res.model_calls)
        self.bump("could_not_look", sum(1 for s in res.steps if s.status == "could_not_look"))
        self.bump("shadow_answered", len(res.shadow))
        if res.answered:
            agreed = sum(1 for v in res.shadow.values() if v == res.value)
            self.bump("shadow_agreed", agreed)
            self.bump("shadow_disagreed", len(res.shadow) - agreed)

    def snapshot(self) -> dict[str, int]:
        """Return every counter, by name (a copy)."""
        return dict(self._counts)


def window(now: Mapping[str, int], then: Mapping[str, int]) -> dict[str, int] | None:
    """Return the counts between two snapshots of one process.

    Returns:
        `now - then` per counter in `now` (a counter absent from `then` started at zero), or None
        when any counter went backwards: the process restarted, and the window is not a count.
    """
    out = {k: v - then.get(k, 0) for k, v in now.items()}
    return None if any(v < 0 for v in out.values()) else out


def fold(rows: Iterable[LedgerRow], *, lifecycle: str | None = None) -> dict[str, int]:
    """Return route counts and model calls from decision rows (kind `DECISION_KIND`).

    What a watcher with only the ledger reads: the rows of one window, folded into the counts
    `health` takes. A row of another kind, another lifecycle, or with no known route is skipped.

    Args:
        rows: Ledger rows, any kinds.
        lifecycle: Only this lifecycle's rows; None for all.

    Returns:
        A count per route and `model_calls`. Never raises.
    """
    out = dict.fromkeys((*ROUTES, "model_calls"), 0)
    for row in rows:
        route = row.metrics.get("route")
        if row.kind != DECISION_KIND or route not in ROUTES or (lifecycle is not None and row.subject != lifecycle):
            continue
        out[str(route)] += 1
        calls = row.metrics.get("model_calls")
        out["model_calls"] += calls if isinstance(calls, int) and not isinstance(calls, bool) else 0
    return out


def rates(counts: Mapping[str, Any]) -> dict[str, float | None]:
    """Return `no_model_rate`, `model_rate` and `abstain_rate` over decided requests.

    Returns:
        Each rate, or None for all three when no request was decided (or a count is missing or
        not an integer). Never raises.
    """
    parts = [counts.get(r) for r in ("coded", "model", "abstain")]
    nums = [p for p in parts if isinstance(p, int) and not isinstance(p, bool) and p >= 0]
    if len(nums) != len(parts) or sum(nums) == 0:
        return {"no_model_rate": None, "model_rate": None, "abstain_rate": None}
    coded, model, abstain = nums
    decided = coded + model + abstain
    return {"no_model_rate": coded / decided, "model_rate": model / decided, "abstain_rate": abstain / decided}


def health(
    counts: Mapping[str, Any] | None,
    *,
    subject: str = "",
    min_decided: int,
    min_no_model_rate: float,
    max_abstain_rate: float,
) -> Verdict:
    """Return whether one window of counts is healthy, as a `learn.Verdict`.

    Args:
        counts: A `Tally.snapshot`, a `window` of two, or a fold of decision rows; None (a window
            over a restart) could not be read.
        subject: The lifecycle's name.
        min_decided: The fewest decided requests a verdict may be read on (`floor`).
        min_no_model_rate: The no-model rate below which the lifecycle reads `fail`.
        max_abstain_rate: The abstain rate above which it reads `fail`.

    Returns:
        `pass`, `fail`, `insufficient` (too few requests), or `could_not_run` (no counts).
        Never raises.
    """
    if counts is None:
        return g.could_not_run(HEALTH_GATE, "no counts for this window", subject=subject)
    r = rates(counts)
    decided = sum(v for k in ("coded", "model", "abstain") if isinstance(v := counts.get(k), int))
    clauses = [
        g.at_least("decided", decided, min_decided, role="floor"),
        g.at_least("no_model_rate", r["no_model_rate"], min_no_model_rate),
        g.at_most("abstain_rate", r["abstain_rate"], max_abstain_rate),
    ]
    return g.decide(HEALTH_GATE, clauses, subject=subject, unevaluated="insufficient")


__all__ = ["COUNTERS", "DECISION_KIND", "HEALTH_GATE", "Tally", "fold", "health", "rates", "window"]
