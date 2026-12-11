"""`UsageLedger` on Langfuse's Metrics API v2 (extra `[langfuse]`).

Reads the per-call ledger Langfuse recorded through the SDK's `metrics.metrics` call
(`GET /api/public/v2/metrics`) and folds it with `observability.usage_ledger`. Pass the SDK's
async API object: `Langfuse().async_api`, or an `AsyncLangfuseAPI`.

The SDK raises on every non-2xx answer (`Error`, `UnauthorizedError`, `AccessDeniedError`,
`NotFoundError`, `MethodNotAllowedError`, `ApiError`), on a body that is not JSON (`ApiError`),
and lets a body its pydantic model rejects (a `null` body, `data` that is not a list of objects)
escape as a validation error; transport errors and timeouts escape as `httpx` errors. Every one
of them is caught here and read as unreadable (`None`, `LastCall(readable=False)`), never as `[]`
or a zero, and reported as `USAGE_READ_FAILED`.

The request budget is explicit, never the SDK's default (60 s, 2 retries on 5xx/408/409/429):
`timeout_s` (default 10) and `max_retries` (default 0) ride on every request's
`request_options`.

Metrics answers are sums per (name, model, bucket). A metric comes back keyed
`<aggregation>_<measure>` (`count_count`, `sum_totalCost`), a dimension by its field
(`name`, `providedModelName`), a bucket as `time_dimension` (a `'YYYY-MM-DD HH:MM:SS'` UTC
string); empty buckets are gap-filled with zero-count rows, which count against `row_limit` and
are dropped here. A bucketed page that reached `row_limit` is read again as two halves of its
window, cut on a bucket boundary, up to `MAX_SPLITS` deep; a page that is still full, and any full
page with no time bucket, is unreadable (`USAGE_TRUNCATED`). The window's bounds are both
inclusive at millisecond precision, so the first half ends one millisecond before the cut. Filters
may name dimensions only, so priced calls are read through the `costType` dimension
(`usage_ledger.priced_cells`).

Rationale: ADR-0043, ADR-0071.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from llm_ports._extras import extra
from llm_ports.observability._events import EventHook, guarded_events
from llm_ports.observability.usage_ledger import (
    LedgerRow,
    full_page,
    newest,
    priced_cells,
    rollup_days,
    rollup_names,
)
from llm_ports.ports._ledger import DaySpend, LastCall, NameUsage

with extra("langfuse"):
    import langfuse  # noqa: F401  # the extra is what makes the SDK's async API buildable

#: Event: a metrics request raised (transport, timeout, non-2xx, unparseable or rejected body).
USAGE_READ_FAILED = "usage_read_failed"
#: Event: a metrics answer reached `row_limit` and was refused as possibly truncated.
USAGE_TRUNCATED = "usage_read_truncated"
#: The endpoint the SDK call reads, named in events.
ENDPOINT = "api/public/v2/metrics"
#: Metrics v2's maximum `config.row_limit` (its default is 100).
ROW_LIMIT = 1000
#: How many times one bucketed read may halve its window before a full page is unreadable.
MAX_SPLITS = 6

_LOGGER = "llm_ports.adapters.langfuse.ledger"
_GENERATION = {"column": "type", "operator": "=", "value": "GENERATION", "type": "string"}
_ERROR_LEVEL = {"column": "level", "operator": "=", "value": "ERROR", "type": "string"}
_CORE = [("count", "count"), ("totalCost", "sum"), ("totalTokens", "sum")]
_ERR_CAP = 200
_STEP = {"minute": timedelta(minutes=1), "hour": timedelta(hours=1), "day": timedelta(days=1)}
_TICK = timedelta(milliseconds=1)  # Metrics v2 bounds are `>=` and `<=` on a millisecond clock
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_Window = tuple[datetime, datetime]


def _cut(window: _Window, granularity: str) -> datetime | None:
    """A UTC bucket boundary near the middle of `window`, or None when it holds none past its start.

    The boundary at or before the middle, else the next one. A window cut there puts every bucket
    in one half only, so no bucket is answered twice.
    """
    start, end = window
    step = _STEP[granularity]
    at = _EPOCH + ((start + (end - start) / 2 - _EPOCH) // step) * step
    if at <= start:
        at += step
    return at if at <= end else None


def _num(v: Any) -> float:
    """A metrics value as a float; absent or unparseable is 0.

    ClickHouse sends 64-bit ints and decimals as strings. A 0 here is counted by the fold
    (`n_unpriced`, `n_untokened`), never read as a measured zero.

    Raises:
        ValueError: The value parsed to inf or nan. No sum can hold it, and a nan cost compares
            False against any cap, so the read that met it is unreadable.
    """
    try:
        f = float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        raise ValueError(f"non-finite metrics value {v!r}")
    return f


def _bucket(v: Any) -> datetime | None:
    """A `time_dimension` string as a UTC-aware datetime, or None when absent or unparseable."""
    try:
        t = datetime.fromisoformat(str(v).replace(" ", "T"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _row(r: Mapping[str, Any]) -> LedgerRow:
    """One metrics answer row, normalised."""
    return LedgerRow(
        name=r.get("name"),
        model=r.get("providedModelName"),
        bucket=_bucket(r.get("time_dimension")),
        calls=_num(r.get("count_count")),
        cost_usd=_num(r.get("sum_totalCost")),
        tokens=_num(r.get("sum_totalTokens")),
        input_tokens=_num(r["sum_inputTokens"]) if "sum_inputTokens" in r else None,
        output_tokens=_num(r["sum_outputTokens"]) if "sum_outputTokens" in r else None,
        latency_ms=_num(r.get("avg_latency")),
    )


def query(
    window: tuple[datetime, datetime],
    dims: list[str],
    metrics: list[tuple[str, str]],
    *,
    filters: list[dict[str, Any]] | None = None,
    granularity: str | None = None,
) -> dict[str, Any]:
    """Build one Metrics v2 query over generations (without `config`; the ledger adds it).

    Args:
        window: (from, to), UTC-aware.
        dims: Dimension fields to group by.
        metrics: (measure, aggregation) pairs.
        filters: Extra dimension filters, after the generation filter.
        granularity: Time bucket ("minute", "hour", "day"), or None for no time dimension.

    Returns:
        The query object. Never raises.
    """
    return {
        "view": "observations",
        "dimensions": [{"field": d} for d in dims],
        "metrics": [{"measure": m, "aggregation": a} for m, a in metrics],
        "filters": [_GENERATION, *(filters or [])],
        "timeDimension": {"granularity": granularity} if granularity else None,
        "fromTimestamp": window[0].isoformat(),
        "toTimestamp": window[1].isoformat(),
        "orderBy": None,
    }


class LangfuseUsageLedger:
    """`UsageLedger` over the Langfuse SDK's async Metrics v2 call. Never raises.

    Args:
        api: The SDK's async API (`Langfuse().async_api` or an `AsyncLangfuseAPI`); anything with
            an awaitable `metrics.metrics(query=, request_options=)`.
        timeout_s: Seconds per HTTP phase (connect, write, read) of each request, sent as
            `timeout_in_seconds` (the SDK default is 60). A read of several requests (`by_name`
            makes up to three) can take a multiple of it.
        max_retries: Retries per request, sent as `max_retries` (the SDK default is 2).
        read_budget_s: Seconds one whole read (`by_name`, `by_day`, `last_call`) may take across
            every request it makes, halvings included; past it the read is unreadable and
            reported as `USAGE_READ_FAILED`. None sets no bound.
        row_limit: The `config.row_limit` asked for; an answer this long is unreadable.
        now: The clock windows end at (UTC-aware).
        on_event: Receives `USAGE_READ_FAILED` and `USAGE_TRUNCATED`; None logs them to the
            stdlib logger `llm_ports.adapters.langfuse.ledger`.

    Invariants:
        - Every failure reads unreadable (None / `LastCall(readable=False)`), never `[]` or 0.
        - The request budget is always explicit; the SDK's default never applies.
        - A read that ran out of `read_budget_s` is unreadable, never the sum of the pages it got.
        - One read's sums and its priced counts share one window.
    """

    def __init__(
        self,
        api: Any,
        *,
        timeout_s: int = 10,
        max_retries: int = 0,
        read_budget_s: float | None = None,
        row_limit: int = ROW_LIMIT,
        now: Callable[[], datetime] | None = None,
        on_event: EventHook | None = None,
    ) -> None:
        """Bind the SDK API object and the request budget. Never raises."""
        self._api = api
        self._options: dict[str, Any] = {"timeout_in_seconds": timeout_s, "max_retries": max_retries}
        self._limit = row_limit
        self._budget = read_budget_s
        self._now = now or (lambda: datetime.now(UTC))
        self._emit = guarded_events(on_event, _LOGGER)

    @asynccontextmanager
    async def _within_budget(self) -> AsyncIterator[None]:
        """Bound one whole read by `read_budget_s`; an expiry raises a `TimeoutError` that says so."""
        clock = asyncio.timeout(self._budget)
        try:
            async with clock:
                yield
        except TimeoutError:
            if not clock.expired():
                raise
            raise TimeoutError(f"read budget {self._budget:g}s exceeded") from None

    def _window(self, hours: float) -> tuple[datetime, datetime]:
        end = self._now()
        return end - timedelta(hours=hours), end

    def _failed(self, exc: BaseException) -> None:
        self._emit(
            logging.WARNING,
            USAGE_READ_FAILED,
            {"endpoint": ENDPOINT, "error": f"{type(exc).__name__}: {exc}"[:_ERR_CAP]},
        )

    async def _page(self, q: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]] | None, int]:
        """One request's rows, and the size of a page that reached the cap.

        Returns:
            (rows with calls, 0); (None, n) for a page of n rows that reached `row_limit`;
            (None, 0) when unreadable, reported here. Never raises.
        """
        try:
            resp = await self._api.metrics.metrics(
                query=json.dumps({**q, "config": {"row_limit": self._limit}}), request_options=dict(self._options)
            )
            data = resp.data
            if not isinstance(data, list) or not all(isinstance(d, Mapping) for d in data):
                raise TypeError(f"metrics data is not a list of objects: {type(data).__name__}")
            if full_page(len(data), self._limit):
                return None, len(data)
            return [d for d in data if _num(d.get("count_count")) > 0], 0
        except Exception as exc:
            self._failed(exc)
            return None, 0

    def _truncated(self, rows: int) -> None:
        self._emit(logging.WARNING, USAGE_TRUNCATED, {"endpoint": ENDPOINT, "rows": rows, "cap": self._limit})

    async def fetch(self, q: Mapping[str, Any]) -> list[Mapping[str, Any]] | None:
        """Run one query; the rows with calls in them, or None when unreadable.

        Args:
            q: A query from `query`.

        Returns:
            The answer's rows minus gap-fill (zero-count) rows; None when the request raised, the
            body was not a list of objects, a count was not finite, or the page reached
            `row_limit`. Never raises (cancellation propagates).
        """
        rows, full = await self._page(q)
        if full:
            self._truncated(full)
        return rows

    async def fetch_buckets(
        self, window: _Window, dims: list[str], metrics: list[tuple[str, str]], *, granularity: str
    ) -> list[Mapping[str, Any]] | None:
        """Run one bucketed query, halving the window while a page comes back full.

        Args:
            window: (from, to), UTC-aware.
            dims: Dimension fields to group by.
            metrics: (measure, aggregation) pairs.
            granularity: Time bucket ("minute", "hour", "day").

        Returns:
            Every row with calls in it across the window, each bucket answered once; None when a
            read failed, or a page was still full after `MAX_SPLITS` halvings or inside one
            bucket. Never raises (cancellation propagates).
        """
        return await self._halved(window, dims, metrics, granularity, MAX_SPLITS)

    async def _halved(
        self, window: _Window, dims: list[str], metrics: list[tuple[str, str]], granularity: str, splits: int
    ) -> list[Mapping[str, Any]] | None:
        rows, full = await self._page(query(window, dims, metrics, granularity=granularity))
        if not full:
            return rows
        at = _cut(window, granularity) if splits > 0 else None
        if at is None:
            self._truncated(full)
            return None
        older = await self._halved((window[0], at - _TICK), dims, metrics, granularity, splits - 1)
        if older is None:
            return None
        newer = await self._halved((at, window[1]), dims, metrics, granularity, splits - 1)
        return None if newer is None else [*older, *newer]

    async def _priced(self, window: tuple[datetime, datetime]) -> dict[tuple[Any, Any], int] | None:
        rows = await self.fetch(query(window, ["name", "providedModelName", "costType"], [("count", "count")]))
        if rows is None:
            return None
        return priced_cells((r.get("name"), r.get("providedModelName"), _num(r.get("count_count"))) for r in rows)

    async def by_name(self, *, hours: float = 24.0) -> list[NameUsage] | None:
        """Usage per call name over the last `hours` (hour buckets), newest first.

        Args:
            hours: Window length.

        Returns:
            One `NameUsage` per name; `[]` when the window held no calls; None when unreadable.
            A failed priced read counts every call unpriced. Never raises.
        """
        try:
            async with self._within_budget():
                win = self._window(hours)
                rows = await self.fetch_buckets(
                    win, ["name", "providedModelName"], [*_CORE, ("latency", "avg")], granularity="hour"
                )
                errs = await self.fetch(query(win, ["name"], [("count", "count")], filters=[_ERROR_LEVEL]))
                if rows is None or errs is None:
                    return None
                n_err = {e.get("name"): int(_num(e.get("count_count"))) for e in errs}
                return rollup_names([_row(r) for r in rows], errors=n_err, priced=await self._priced(win))
        except Exception as exc:  # a non-finite value, a window no clock can hold: unreadable
            self._failed(exc)
            return None

    async def by_day(self, *, days: int = 7) -> list[DaySpend] | None:
        """Spend per (UTC day, model, name) over the last `days`, newest day then costliest first.

        Args:
            days: Window length in days.

        Returns:
            One `DaySpend` per cell; `[]` when the window held no calls; None when unreadable.
            Never raises.
        """
        try:
            async with self._within_budget():
                win = self._window(days * 24.0)
                rows = await self.fetch_buckets(
                    win,
                    ["name", "providedModelName"],
                    [*_CORE, ("inputTokens", "sum"), ("outputTokens", "sum")],
                    granularity="day",
                )
                if rows is None:
                    return None
                return rollup_days([_row(r) for r in rows], priced=await self._priced(win))
        except Exception as exc:
            self._failed(exc)
            return None

    async def last_call(self, *, hours: float = 2.0) -> LastCall:
        """The newest minute bucket holding a call in the last `hours`.

        Args:
            hours: Window length.

        Returns:
            `LastCall(True, at)`, `at` None when the window held no calls; `LastCall(False)` when
            unreadable. Never raises.
        """
        try:
            async with self._within_budget():
                rows = await self.fetch_buckets(self._window(hours), [], [("count", "count")], granularity="minute")
        except Exception as exc:
            self._failed(exc)
            return LastCall(readable=False)
        if rows is None:
            return LastCall(readable=False)
        return LastCall(readable=True, at=newest(_bucket(r.get("time_dimension")) for r in rows))


__all__ = [
    "ENDPOINT",
    "MAX_SPLITS",
    "ROW_LIMIT",
    "USAGE_READ_FAILED",
    "USAGE_TRUNCATED",
    "LangfuseUsageLedger",
    "query",
]
