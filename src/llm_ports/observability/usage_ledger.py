"""The honesty rules of a usage ledger read, over rows an adapter has already normalised.

A tracing backend's metrics endpoint answers with SUMS per (name, model, time bucket). Four ways
those sums lie about spend, and the rule here for each:

- A truncated answer understates the ledger. A page that reached the row cap is unreadable
  (`full_page`), never a sum.
- A cost sum hides unpriced calls: 777 calls of which 3 were priced sum positive and look
  priced. Unpriced is counted per (name, model) cell from a separate priced count
  (`priced_cells`), and a missing priced count makes every call unpriced (fails closed).
- A cell that reported no tokens is counted (`n_untokened`), not read as zero usage.
- A side (input, output) the rows never carried is unknown (None), never 0 tokens.

Gap-filled empty buckets are the adapter's to drop before rows reach here.

Invariants:
    - Pure: no I/O, no clock.
    - A `LedgerRow` holds finite numbers only (it refuses inf and nan). `rollup_names` and
      `rollup_days` raise only `OverflowError`, when finite rows sum past the float range.

Rationale: ADR-0043.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from llm_ports.ports._ledger import DaySpend, NameUsage

#: (name, model): the cell unpriced calls are counted in.
Cell = tuple[str | None, str | None]


@dataclass(frozen=True)
class LedgerRow:
    """One (name, model, bucket) row of a metrics answer, normalised.

    Attributes:
        name: The call name.
        model: The model the backend recorded.
        bucket: Start of the time bucket (UTC-aware), or None when absent or unparseable.
        calls: Calls in the row.
        cost_usd: Summed cost (0 when absent: `n_unpriced` says how much of it is missing).
        tokens: Summed total tokens.
        input_tokens: Summed input tokens, or None when the backend did not return that side.
        output_tokens: Summed output tokens, or None when the backend did not return that side.
        latency_ms: Mean latency of the row's calls in milliseconds.
    """

    name: str | None
    model: str | None
    bucket: datetime | None
    calls: float
    cost_usd: float = 0.0
    tokens: float = 0.0
    input_tokens: float | None = None
    output_tokens: float | None = None
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        """Refuse a non-finite number: no sum holds it, and a nan cost passes every cap check.

        Raises:
            ValueError: A numeric field is inf or nan.
        """
        for v in (self.calls, self.cost_usd, self.tokens, self.input_tokens, self.output_tokens, self.latency_ms):
            if v is not None and not math.isfinite(v):
                raise ValueError(f"LedgerRow holds a non-finite number: {v!r}")


def full_page(rows: int, cap: int) -> bool:
    """Return True when an answer of `rows` rows may have been cut at the backend's `cap`.

    Args:
        rows: Rows the answer held (gap-fill rows included: they count against the cap).
        cap: The row limit the query asked for.

    Returns:
        True when `rows` >= `cap`: the read is unreadable, not a sum. Never raises.
    """
    return rows >= cap


def priced_cells(counts: Iterable[tuple[str | None, str | None, float]]) -> dict[Cell, int]:
    """Fold (name, model, calls) rows of a per-cost-key count into priced calls per cell.

    A backend that explodes each priced call into one row per cost key (input, output, total)
    gives no row at all for a call it never priced. Every priced call carries at least one key,
    so the MAX count over a cell's keys is at most its priced calls: a lower bound whose error
    runs toward "unpriced", the side that fails closed.

    Args:
        counts: One (name, model, calls) per (name, model, cost key) row.

    Returns:
        {(name, model): priced calls, a lower bound}.

    Raises:
        ValueError: A `calls` is inf or nan.
    """
    out: dict[Cell, int] = {}
    for name, model, n in counts:
        if not math.isfinite(n):
            raise ValueError(f"non-finite priced count {n!r}")
        out[(name, model)] = max(out.get((name, model), 0), int(n))
    return out


@dataclass
class _Acc:
    n: int = 0
    cost_usd: float = 0.0
    tokens: int = 0
    n_unpriced: int = 0
    n_untokened: int = 0
    lat: float = 0.0
    last_ts: datetime | None = None
    io: dict[str, int] = field(default_factory=dict)


def _rollup(
    rows: Iterable[LedgerRow], key: Callable[[LedgerRow], tuple[Any, ...]], priced: Mapping[Cell, int] | None
) -> dict[tuple[Any, ...], _Acc]:
    """Fold rows into per-key sums; unpriced per (name, model) cell (see the module docstring).

    A key holding a whole cell gets that cell's unpriced count exactly; a key holding a slice of
    it (one day) gets min(slice calls, cell unpriced), an upper bound on its own share.
    """
    cells: dict[tuple[Any, ...], list[Any]] = {}  # (*key, model) -> [calls, tokens, cell]
    whole: dict[Cell, float] = {}
    out: dict[tuple[Any, ...], _Acc] = {}
    for r in rows:
        k, c = key(r), (r.name, r.model)
        whole[c] = whole.get(c, 0.0) + r.calls
        cell = cells.setdefault((*k, r.model), [0.0, 0.0, c])
        cell[0] += r.calls
        cell[1] += r.tokens
        acc = out.setdefault(k, _Acc())
        acc.n += int(r.calls)
        acc.cost_usd += r.cost_usd
        acc.tokens += int(r.tokens)
        for side, v in (("input", r.input_tokens), ("output", r.output_tokens)):
            if v is not None:
                acc.io[side] = acc.io.get(side, 0) + int(v)
        acc.lat += r.latency_ms * r.calls
        if r.bucket is not None and (acc.last_ts is None or r.bucket > acc.last_ts):
            acc.last_ts = r.bucket
    for (*head, _model), (n, t, c) in cells.items():
        acc = out[tuple(head)]
        if t == 0:
            acc.n_untokened += int(n)
        # No priced row for a cell = none of its calls priced; no priced read = all unpriced.
        unpriced = n if priced is None else max(0.0, whole[c] - priced.get(c, 0))
        acc.n_unpriced += int(min(n, unpriced))
    return out


_EPOCH = datetime.min.replace(tzinfo=UTC)


def rollup_names(
    rows: Iterable[LedgerRow], *, errors: Mapping[str | None, int], priced: Mapping[Cell, int] | None
) -> list[NameUsage]:
    """Usage per call name, newest bucket first.

    Args:
        rows: The window's rows, gap-fill already dropped.
        errors: Error-level calls per name over the same window.
        priced: `priced_cells` over the same window, or None when that read failed (every call
            then counts unpriced).

    Returns:
        One `NameUsage` per name, sorted by `last_ts` descending (None last).

    Raises:
        OverflowError: Finite rows whose sums overflow the float range.
    """
    out = [
        NameUsage(
            name,
            a.n,
            errors.get(name, 0),
            a.tokens,
            a.cost_usd,
            a.n_unpriced,
            a.n_untokened,
            a.last_ts,
            a.lat / a.n / 1000.0 if a.n else None,
        )
        for (name,), a in _rollup(rows, lambda r: (r.name,), priced).items()
    ]
    out.sort(key=lambda u: u.last_ts or _EPOCH, reverse=True)
    return out


def rollup_days(rows: Iterable[LedgerRow], *, priced: Mapping[Cell, int] | None) -> list[DaySpend]:
    """Spend per (UTC day, model, name), newest day first and costliest first within a day.

    Args:
        rows: The window's day-bucketed rows, gap-fill already dropped.
        priced: `priced_cells` over the same window, or None when that read failed.

    Returns:
        One `DaySpend` per (day, model, name). A token side no row carried is None.

    Raises:
        OverflowError: Finite rows whose sums overflow the float range.
    """
    acc = _rollup(rows, lambda r: (r.bucket.date() if r.bucket else None, r.model, r.name), priced)
    out = [
        DaySpend(
            day,
            model,
            name,
            a.n,
            a.tokens,
            a.io.get("input"),
            a.io.get("output"),
            a.cost_usd,
            a.n_unpriced,
            a.n_untokened,
        )
        for (day, model, name), a in acc.items()
    ]
    out.sort(key=lambda s: (s.day.isoformat() if s.day else "", s.cost_usd), reverse=True)
    return out


def newest(buckets: Iterable[datetime | None]) -> datetime | None:
    """Return the latest non-None bucket, or None when there is none. Never raises on datetimes."""
    ts = [b for b in buckets if b is not None]
    return max(ts) if ts else None


@dataclass(frozen=True)
class Outcome:
    """What one call name produced over a window, from the consumer's own record of its runs.

    Attributes:
        name: The call name, the same string the ledger records.
        runs: Runs in the window.
        accepted: Runs whose result was kept. An abstention is neither accepted nor a failure.
        compute_seconds: Wall seconds of compute the runs held, or None when not recorded.
    """

    name: str
    runs: int
    accepted: int
    compute_seconds: float | None = None


@dataclass(frozen=True)
class OutcomeCost:
    """One call name's outcomes joined to its ledger usage. Either side may be absent.

    Attributes:
        name: The call name; None is the ledger's calls that carry no name.
        outcome: Its runs, or None when the ledger saw calls nothing recorded an outcome for.
        usage: Its ledger usage, or None when it ran and the ledger never saw it.

    Invariants:
        - A side that is absent reads None, never 0: unmeasured spend is not free, and a name
          with no outcome record has no accepted count to divide by.
        - A rate with no accepted runs is None, not zero and not infinity.
    """

    name: str | None
    outcome: Outcome | None
    usage: NameUsage | None

    @property
    def cost_known(self) -> bool:
        """True when the ledger saw this name."""
        return self.usage is not None

    @property
    def usd(self) -> float | None:
        """The ledger's cost sum; a lower bound when `cost_understated`."""
        return self.usage.cost_usd if self.usage else None

    @property
    def cost_understated(self) -> bool:
        """True when some of the name's calls carry no cost, so `usd` is short of the truth."""
        return bool(self.usage and self.usage.n_unpriced > 0)

    @property
    def usd_per_accepted(self) -> float | None:
        """Cost per accepted run; None without both sides or with nothing accepted."""
        return _per(self.usd, self.outcome.accepted if self.outcome else None)

    @property
    def compute_seconds_per_accepted(self) -> float | None:
        """Compute seconds per accepted run; None without an outcome or with nothing accepted."""
        o = self.outcome
        return _per(o.compute_seconds, o.accepted) if o else None


def _per(total: float | None, accepted: int | None) -> float | None:
    return total / accepted if total is not None and accepted else None


def cost_per_outcome(outcomes: Iterable[Outcome], usage: Iterable[NameUsage] | None) -> list[OutcomeCost]:
    """Join what each call name produced to what the ledger says it cost.

    Args:
        outcomes: One `Outcome` per call name that ran.
        usage: The ledger's usage per name over the same window, or None when the ledger could
            not be read (every name then has no known cost).

    Returns:
        One row per name on either side, largest first by compute seconds and then by cost
        (an unknown sorts as 0 and still reads None). A name that ran is a row even when the
        ledger never saw it, and a name the ledger saw is a row even when nothing ran under it.

    Never raises on well-typed input.
    """
    by_name = {u.name: u for u in (usage or [])}
    rows = [OutcomeCost(o.name, o, by_name.pop(o.name, None)) for o in outcomes]
    rows += [OutcomeCost(name, None, u) for name, u in by_name.items()]
    rows.sort(key=_largest_first, reverse=True)
    return rows


def _largest_first(row: OutcomeCost) -> tuple[float, float]:
    """An ordering key only: an unknown has to sit somewhere, and the row still reads None."""
    compute = row.outcome.compute_seconds if row.outcome else None
    return (compute or 0.0, row.usd or 0.0)  # zero-ok: ordering key only, never read as a value


@dataclass(frozen=True)
class OutcomeTotals:
    """Sums over `cost_per_outcome` rows that add only what was measured and count what was not.

    Attributes:
        names: Rows.
        compute_seconds: Summed over the rows that recorded it.
        compute_unknown: Rows with no compute seconds.
        usd: Summed over the rows the ledger saw.
        usd_unknown: Rows the ledger never saw.
        accepted: Summed over the rows with an outcome.
        priced: Rows with a known cost and at least one accepted run.
        running_without_cost: Names that ran with no known cost.
        complete: True when the ledger was readable and no name ran without a known cost.
    """

    names: int
    compute_seconds: float
    compute_unknown: int
    usd: float
    usd_unknown: int
    accepted: int
    priced: int
    running_without_cost: tuple[str, ...]
    complete: bool


def outcome_totals(rows: Iterable[OutcomeCost], *, ledger_readable: bool) -> OutcomeTotals:
    """Total `cost_per_outcome` rows without folding an unknown in as zero.

    Args:
        rows: The joined rows.
        ledger_readable: False when the ledger read failed; the totals are then never `complete`.

    Returns:
        The `OutcomeTotals`. Never raises on well-typed input.
    """
    rs = list(rows)
    compute = [r.outcome.compute_seconds for r in rs if r.outcome and r.outcome.compute_seconds is not None]
    without = tuple(r.outcome.name for r in rs if not r.cost_known and r.outcome and r.outcome.runs)
    return OutcomeTotals(
        names=len(rs),
        compute_seconds=sum(compute),
        compute_unknown=len(rs) - len(compute),
        usd=sum(r.usd for r in rs if r.usd is not None),
        usd_unknown=sum(1 for r in rs if r.usd is None),
        accepted=sum(r.outcome.accepted for r in rs if r.outcome),
        priced=sum(1 for r in rs if r.cost_known and r.outcome and r.outcome.accepted),
        running_without_cost=without,
        complete=ledger_readable and not without,
    )


__all__ = [
    "Cell",
    "LedgerRow",
    "Outcome",
    "OutcomeCost",
    "OutcomeTotals",
    "cost_per_outcome",
    "full_page",
    "newest",
    "outcome_totals",
    "priced_cells",
    "rollup_days",
    "rollup_names",
]
