"""The usage ledger port: what the calls a tracing backend recorded cost, read back per name and per day.

A ledger read answers a spend question ("what did the last day of calls cost?") from the
backend that recorded the calls. The port's one rule is that an answer it could not read is
NOT an answer of zero: a read that failed, timed out, was refused, or came back truncated is
`None`, and a caller holding a spend cap refuses on `None` instead of reading "$0 spent".

Invariants:
    - Pure value types and a Protocol: no I/O here.
    - Unreadable is `None` (or `LastCall.readable` False), never `[]`, never a zero.
    - `[]` means the ledger was read and held no calls in the window.
    - Timestamps are UTC-aware.

Rationale: ADR-0043.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol


@dataclass(frozen=True)
class NameUsage:
    """One call name's usage over a window.

    Attributes:
        name: The recorded call name (the generation name in the backend).
        n: Calls in the window.
        n_err: Calls the backend recorded at error level.
        tokens: Total tokens summed over the calls.
        cost_usd: Cost summed over the calls the backend priced; a lower bound when
            `n_unpriced` > 0.
        n_unpriced: Calls carrying no cost (an upper bound: see `observability.usage_ledger`).
        n_untokened: Calls in a (name, model) cell that reported zero tokens.
        last_ts: Start of the newest time bucket holding a call (never later than the truth),
            or None when no bucket was readable.
        avg_latency_s: Call-weighted mean latency in seconds, or None when `n` is 0.
    """

    name: str | None
    n: int
    n_err: int
    tokens: int
    cost_usd: float
    n_unpriced: int
    n_untokened: int
    last_ts: datetime | None
    avg_latency_s: float | None


@dataclass(frozen=True)
class DaySpend:
    """One (day, model, name) cell's spend.

    Attributes:
        day: The UTC day, or None when the backend's bucket was unparseable.
        model: The model the backend recorded.
        name: The recorded call name.
        calls: Calls in the cell.
        tokens: Total tokens.
        input_tokens: Input tokens, or None when the backend never reported that side.
        output_tokens: Output tokens, or None when the backend never reported that side.
        cost_usd: Cost of the priced calls (a lower bound when `n_unpriced` > 0).
        n_unpriced: Calls carrying no cost (an upper bound on the cell's own share).
        n_untokened: Calls in the cell's (name, model) slice that reported zero tokens.
    """

    day: date | None
    model: str | None
    name: str | None
    calls: int
    tokens: int
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float
    n_unpriced: int
    n_untokened: int


@dataclass(frozen=True)
class LastCall:
    """When the newest recorded call happened.

    Attributes:
        readable: False when the ledger could not be read; `at` is then None and means nothing.
        at: Start of the newest bucket holding a call, or None when the window held none.
    """

    readable: bool
    at: datetime | None = None


class UsageLedger(Protocol):
    """Read back what recorded calls cost. Every method never raises; unreadable is `None`."""

    async def by_name(self, *, hours: float = 24.0) -> list[NameUsage] | None:
        """Usage per call name over the last `hours`, newest first; None when unreadable."""
        ...

    async def by_day(self, *, days: int = 7) -> list[DaySpend] | None:
        """Spend per (day, model, name) over the last `days`, newest day and cost first; None when unreadable."""
        ...

    async def last_call(self, *, hours: float = 2.0) -> LastCall:
        """The newest call in the last `hours`; `readable` False when the ledger could not be read."""
        ...


__all__ = ["DaySpend", "LastCall", "NameUsage", "UsageLedger"]
