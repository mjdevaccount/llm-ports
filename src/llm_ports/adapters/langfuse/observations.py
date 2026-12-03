"""The per-call line-item feed on a Langfuse v4 server: the Observations API v2.

Metrics v2 (`ledger`) aggregates; a "what ran" drill-down needs one row per call, which on v4 is
`GET /api/public/v2/observations` (ClickHouse, the real-time read path). This adapter reads it
through the SDK's async API (`Langfuse().async_api`), which already types the response, and turns
each generation into an `Observation`.

Shapes, read against a v4.63 server: rows newest-first (not relied on; the feed sorts), token
counts in `usageDetails` `input`/`output`/`total`, consumer fields in `metadata`, and the
`metadata` / `level` / `name` / `id any of` filters each select and exclude live rows. v3 has no
Observations v2, so on a server older than v4 the feed is unreadable, never empty.

Invariants:
    - None = unreadable (no API, a v3 server, any request or parse failure), never `[]`. `[]` is
      a read that found no calls.
    - An observation that matched no model row was never priced: its cost is None, never 0.
    - The request budget is always explicit (`timeout_s`, `max_retries`); the SDK's default (60 s,
      two retries) never applies.
    - Timestamps leave UTC-aware, as the SDK parses them.

Rationale: ADR-0054.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from llm_ports.observability._events import EventHook, guarded_events

#: The fields asked for on every read.
FIELDS = "core,basic,io,metadata,model,usage"
#: Characters of input/output kept on a row by default.
PREVIEW = 400
#: Ids per `by_ids` request (a v4.63 server answered an `any of` id filter of this size exactly).
IDS_PER_READ = 100
#: The largest `limit` one `activity` read asks for (a page holds 1000).
MAX_LIMIT = 500
#: Event: a feed read raised (transport, timeout, non-2xx, unparseable body).
FEED_READ_FAILED = "observations_read_failed"
#: The endpoint, named in events.
ENDPOINT = "api/public/v2/observations"

_LOGGER = "llm_ports.adapters.langfuse.observations"
_ERR_CAP = 200
_GENERATION = {"type": "string", "column": "type", "operator": "=", "value": "GENERATION"}


@dataclass(frozen=True, slots=True)
class Observation:
    """One generation, as the feed reads it.

    Attributes:
        id: The observation id.
        trace_id: Its trace.
        name: The observation name.
        model: The model name the call reported.
        start_time: When it started (UTC-aware); None when absent.
        end_time: When it ended (UTC-aware); None when absent.
        input_tokens: `usageDetails.input`; None when absent.
        output_tokens: `usageDetails.output`; None when absent.
        total_tokens: `usageDetails.total`; None when absent.
        cost_usd: The total cost; None when the call matched no model row (unpriced, never free).
        level: `DEFAULT`, `DEBUG`, `WARNING` or `ERROR`.
        status_message: The status message; None when blank.
        input_preview: The first `preview` characters of the input; None when there was none.
        output_preview: The same for the output.
        metadata: The observation's metadata (the consumer's own fields).
    """

    id: str
    trace_id: str | None
    name: str | None
    model: str | None
    start_time: datetime | None
    end_time: datetime | None
    input_tokens: float | None
    output_tokens: float | None
    total_tokens: float | None
    cost_usd: float | None
    level: str | None
    status_message: str | None
    input_preview: str | None
    output_preview: str | None
    metadata: Mapping[str, Any]


def observation(o: Any, preview: int = PREVIEW) -> Observation:
    """One SDK `ObservationV2` as an `Observation`. Pure.

    Args:
        o: The SDK row.
        preview: Characters of input/output kept.

    Returns:
        The row.
    """
    usage = o.usage_details or {}
    cost = o.total_cost
    if not cost and o.internal_model_id is None:
        cost = None
    return Observation(
        id=o.id,
        trace_id=o.trace_id,
        name=o.name,
        model=o.model,
        start_time=o.start_time,
        end_time=o.end_time,
        input_tokens=usage.get("input"),
        output_tokens=usage.get("output"),
        total_tokens=usage.get("total"),
        cost_usd=cost,
        level=getattr(o.level, "value", o.level),
        status_message=o.status_message or None,
        input_preview=None if o.input is None else str(o.input)[:preview],
        output_preview=None if o.output is None else str(o.output)[:preview],
        metadata=dict(o.metadata or {}),
    )


def _str_filter(column: str, value: str) -> dict[str, Any]:
    return {"type": "string", "column": column, "operator": "=", "value": value}


def _newest_first(rows: list[Observation]) -> list[Observation]:
    epoch = datetime.min.replace(tzinfo=UTC)
    return sorted(rows, key=lambda r: r.start_time or epoch, reverse=True)


class LangfuseObservationFeed:
    """The line-item feed over the SDK's async Observations v2 call. Never raises.

    Args:
        api: A zero-argument callable returning the SDK's async API (`Langfuse().async_api`) or
            None when there is no client; anything with an awaitable
            `observations.get_many(fields=, filter=, limit=, request_options=)`.
        server_major: Awaits the server's major version (`ServerVersion.major`); below 4 or None
            reads unreadable.
        timeout_s: Seconds per request, sent as `timeout_in_seconds`.
        max_retries: Retries per request, sent as `max_retries`.
        now: The clock windows end at (UTC-aware).
        on_event: Receives `FEED_READ_FAILED`; None logs it to
            `llm_ports.adapters.langfuse.observations`.
    """

    def __init__(
        self,
        api: Callable[[], Any],
        server_major: Callable[[], Awaitable[int | None]],
        *,
        timeout_s: float = 10.0,
        max_retries: int = 0,
        now: Callable[[], datetime] | None = None,
        on_event: EventHook | None = None,
    ) -> None:
        """Bind the API, the version read and the request budget. Never raises."""
        self._api = api
        self._major = server_major
        self._options: dict[str, Any] = {"timeout_in_seconds": timeout_s, "max_retries": max_retries}
        self._now = now or (lambda: datetime.now(UTC))
        self._emit = guarded_events(on_event, _LOGGER)

    async def _observations(self) -> Any:
        major = await self._major()
        if major is None or major < 4:  # unknown is unreadable, never "new enough"
            return None
        api = self._api()
        return None if api is None else api.observations

    def _failed(self, read: str, exc: BaseException) -> None:
        self._emit(
            logging.WARNING,
            FEED_READ_FAILED,
            {"endpoint": ENDPOINT, "read": read, "error": f"{type(exc).__name__}: {exc}"[:_ERR_CAP]},
        )

    async def activity(
        self,
        *,
        hours: float,
        limit: int,
        name: str | None = None,
        metadata: Mapping[str, str] | None = None,
        errors_only: bool = False,
        preview: int = PREVIEW,
    ) -> list[Observation] | None:
        """The generations started in the last `hours`, newest first; one page.

        Args:
            hours: The window.
            limit: Rows wanted, clamped to 1..`MAX_LIMIT`.
            name: Only observations with this name.
            metadata: Only observations whose metadata has each key equal to its value.
            errors_only: Only `ERROR`-level observations.
            preview: Characters of input/output kept.

        Returns:
            The rows; `[]` when none matched; None when unreadable. Never raises (cancellation
            propagates).
        """
        obs = await self._observations()
        if obs is None:
            return None
        start = self._now() - timedelta(hours=hours)
        filters: list[dict[str, Any]] = [
            _GENERATION,
            {"type": "datetime", "column": "startTime", "operator": ">=", "value": start.isoformat()},
        ]
        if name:
            filters.append(_str_filter("name", name))
        for key, value in (metadata or {}).items():
            filters.append({"type": "stringObject", "column": "metadata", "key": key, "operator": "=", "value": value})
        if errors_only:
            filters.append(_str_filter("level", "ERROR"))
        try:
            r = await obs.get_many(
                fields=FIELDS,
                filter=json.dumps(filters),
                limit=min(max(int(limit), 1), MAX_LIMIT),
                request_options=dict(self._options),
            )
            rows = [observation(o, preview) for o in r.data]
        except Exception as exc:
            self._failed("activity", exc)
            return None
        return _newest_first(rows)

    async def by_ids(self, ids: Sequence[str], *, preview: int = PREVIEW) -> list[Observation] | None:
        """The observations with these ids, in batches of `IDS_PER_READ`; order is not the caller's.

        Args:
            ids: Observation ids.
            preview: Characters of input/output kept.

        Returns:
            The rows found; `[]` for no ids; None when unreadable (any batch failing). Never
            raises (cancellation propagates).
        """
        if not ids:
            return []
        obs = await self._observations()
        if obs is None:
            return None
        rows: list[Observation] = []
        try:
            for i in range(0, len(ids), IDS_PER_READ):
                chunk = list(ids[i : i + IDS_PER_READ])
                flt = [{"type": "stringOptions", "column": "id", "operator": "any of", "value": chunk}]
                r = await obs.get_many(
                    fields=FIELDS, filter=json.dumps(flt), limit=len(chunk), request_options=dict(self._options)
                )
                rows += [observation(o, preview) for o in r.data]
        except Exception as exc:
            self._failed("by_ids", exc)
            return None
        return rows


__all__ = [
    "ENDPOINT",
    "FEED_READ_FAILED",
    "FIELDS",
    "IDS_PER_READ",
    "MAX_LIMIT",
    "PREVIEW",
    "LangfuseObservationFeed",
    "Observation",
    "observation",
]
