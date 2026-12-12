"""LangfuseUsageLedger over the REAL SDK client (`AsyncLangfuseAPI`), mocked at the HTTP layer
(`httpx.MockTransport`): every way the SDK fails -- transport error, timeout, each non-2xx it
raises on, a non-JSON body, a body its pydantic model rejects -- reads unreadable, never `[]` or
0; the request budget is the ledger's, never the SDK's default; a full page is refused."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pytest
from langfuse.api import AsyncLangfuseAPI

from llm_ports.adapters.langfuse import ledger as lg
from llm_ports.adapters.langfuse.ledger import LangfuseUsageLedger
from llm_ports.ports import DaySpend, LastCall, NameUsage, UsageLedger

NOW = datetime(2026, 3, 4, 12, 0, tzinfo=UTC)
Handler = Callable[[httpx.Request], httpx.Response]


def _q(req: httpx.Request) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(req.url.params["query"])
    return out


def _dims(req: httpx.Request) -> list[str]:
    return [d["field"] for d in _q(req)["dimensions"]]


def ledger(
    handler: Handler, *, events: list[tuple[int, str, Mapping[str, Any]]] | None = None, **kw: Any
) -> LangfuseUsageLedger:
    api = AsyncLangfuseAPI(
        base_url="http://ledger.test",
        username="pk",
        password="sk",
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    hook = (lambda lvl, ev, f: events.append((lvl, ev, f))) if events is not None else None
    return LangfuseUsageLedger(api, now=lambda: NOW, on_event=hook, **kw)


# A day of calls: two names, one model, hour buckets; one gap-fill row; one name partly priced.
HOURLY = [
    {
        "name": "summarize",
        "providedModelName": "model-a",
        "time_dimension": "2026-03-04 09:00:00",
        "count_count": "4",
        "sum_totalCost": "0.04",
        "sum_totalTokens": "400",
        "avg_latency": "500",
    },
    {
        "name": "summarize",
        "providedModelName": "model-a",
        "time_dimension": "2026-03-04 11:00:00",
        "count_count": 2,
        "sum_totalCost": 0.02,
        "sum_totalTokens": 200,
        "avg_latency": 2000,
    },
    {
        "name": "classify",
        "providedModelName": "model-a",
        "time_dimension": "2026-03-04 10:00:00",
        "count_count": "3",
        "sum_totalCost": "0",
        "sum_totalTokens": "0",
        "avg_latency": "100",
    },
    {
        "name": "classify",
        "providedModelName": "model-a",
        "time_dimension": "2026-03-04 08:00:00",
        "count_count": "0",
        "sum_totalCost": "0",
        "sum_totalTokens": "0",
        "avg_latency": "0",
    },  # gap fill
]
ERRORS = [{"name": "summarize", "count_count": "1"}]
PRICED = [  # summarize: 5 of its 6 calls priced (max over cost keys); classify: none
    {"name": "summarize", "providedModelName": "model-a", "costType": "input", "count_count": "5"},
    {"name": "summarize", "providedModelName": "model-a", "costType": "output", "count_count": "4"},
]
DAILY = [
    {
        "name": "summarize",
        "providedModelName": "model-a",
        "time_dimension": "2026-03-03 00:00:00",
        "count_count": "6",
        "sum_totalCost": "0.06",
        "sum_totalTokens": "600",
        "sum_inputTokens": "500",
        "sum_outputTokens": "100",
    },
    {
        "name": "summarize",
        "providedModelName": "model-a",
        "time_dimension": "2026-03-04 00:00:00",
        "count_count": "2",
        "sum_totalCost": "0.01",
        "sum_totalTokens": "50",
        "sum_inputTokens": "40",
        "sum_outputTokens": "10",
    },
]
MINUTES = [
    {"time_dimension": "2026-03-04 11:58:00", "count_count": "1"},
    {"time_dimension": "2026-03-04 11:59:00", "count_count": "0"},  # gap fill: not a call
    {"time_dimension": "2026-03-04 11:40:00", "count_count": "2"},
]


def served(hourly: list[Any] = HOURLY, daily: list[Any] = DAILY, priced: Any = PRICED) -> Handler:
    def handle(req: httpx.Request) -> httpx.Response:
        q, dims = _q(req), _dims(req)
        if "costType" in dims:
            return priced if isinstance(priced, httpx.Response) else httpx.Response(200, json={"data": priced})
        if len(q["filters"]) > 1:
            return httpx.Response(200, json={"data": ERRORS})
        gran = (q["timeDimension"] or {}).get("granularity")
        data = {"hour": hourly, "day": daily, "minute": MINUTES}[gran]
        return httpx.Response(200, json={"data": data})

    return handle


def test_it_is_a_usage_ledger() -> None:
    led: UsageLedger = ledger(served())
    assert led is not None


async def test_by_name_folds_the_day_honestly() -> None:
    got = await ledger(served()).by_name(hours=24)
    assert got == [
        NameUsage(
            "summarize",
            n=6,
            n_err=1,
            tokens=600,
            cost_usd=pytest.approx(0.06),
            n_unpriced=1,
            n_untokened=0,
            last_ts=datetime(2026, 3, 4, 11, tzinfo=UTC),
            avg_latency_s=pytest.approx((4 * 500 + 2 * 2000) / 6 / 1000),
        ),
        NameUsage(
            "classify",
            n=3,
            n_err=0,
            tokens=0,
            cost_usd=0.0,
            n_unpriced=3,
            n_untokened=3,
            last_ts=datetime(2026, 3, 4, 10, tzinfo=UTC),
            avg_latency_s=pytest.approx(0.1),
        ),
    ]


async def test_the_query_is_the_metrics_v2_shape_over_one_window() -> None:
    seen: list[httpx.Request] = []

    def recorder(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return served()(req)

    await ledger(recorder).by_name(hours=24)
    assert [r.url.path for r in seen] == ["/api/public/v2/metrics"] * 3
    qs = [_q(r) for r in seen]
    assert {(q["fromTimestamp"], q["toTimestamp"]) for q in qs} == {("2026-03-03T12:00:00+00:00", NOW.isoformat())}
    assert all(q["config"] == {"row_limit": 1000} and q["view"] == "observations" for q in qs)
    assert all(
        q["filters"][0] == {"column": "type", "operator": "=", "value": "GENERATION", "type": "string"} for q in qs
    )
    assert qs[1]["filters"][1]["column"] == "level"


async def test_the_request_budget_is_the_ledgers_not_the_sdk_default() -> None:
    calls: list[httpx.Request] = []

    def unavailable(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return httpx.Response(503, json={"message": "unavailable"})

    assert await ledger(unavailable).last_call() == LastCall(readable=False)
    assert len(calls) == 1  # max_retries 0: the SDK would retry twice
    assert calls[0].extensions["timeout"]["read"] == 10  # timeout_s 10: the SDK default is 60

    calls.clear()
    assert await ledger(unavailable, timeout_s=3, max_retries=1).last_call() == LastCall(readable=False)
    assert len(calls) == 2 and calls[0].extensions["timeout"]["read"] == 3


def _raises(exc: Exception) -> Handler:
    def handle(req: httpx.Request) -> httpx.Response:
        raise exc

    return handle


def _status(code: int) -> Handler:
    def handle(req: httpx.Request) -> httpx.Response:
        return httpx.Response(code, json={"message": "no"})

    return handle


FAILURES: dict[str, Handler] = {
    "transport": _raises(httpx.ConnectError("refused")),
    "timeout": _raises(httpx.ReadTimeout("slow")),
    **{f"http_{s}": _status(s) for s in (400, 401, 403, 404, 405, 408, 429, 500, 502, 503)},
    "http_500_text": lambda req: httpx.Response(500, text="<html>down</html>"),
    "not_json": lambda req: httpx.Response(200, text="<html>login</html>"),
    "null_body": lambda req: httpx.Response(200, json=None),
    "no_data_key": lambda req: httpx.Response(200, json={"rows": []}),
    "data_not_a_list": lambda req: httpx.Response(200, json={"data": "x"}),
    "data_null": lambda req: httpx.Response(200, json={"data": None}),
    "rows_not_objects": lambda req: httpx.Response(200, json={"data": [1, 2]}),
}


@pytest.mark.parametrize("handler", list(FAILURES.values()), ids=list(FAILURES))
async def test_every_sdk_failure_reads_unreadable_never_empty(handler: Handler) -> None:
    events: list[tuple[int, str, Mapping[str, Any]]] = []
    led = ledger(handler, events=events)
    assert await led.by_name() is None
    assert await led.by_day() is None
    assert await led.last_call() == LastCall(readable=False)
    assert events and {e[1] for e in events} == {lg.USAGE_READ_FAILED}
    assert all(e[0] == logging.WARNING and e[2]["endpoint"] == lg.ENDPOINT and e[2]["error"] for e in events)


async def test_one_failed_read_of_two_makes_the_whole_answer_unreadable() -> None:
    def errors_down(req: httpx.Request) -> httpx.Response:
        if len(_q(req)["filters"]) > 1:
            return httpx.Response(500)
        return served()(req)

    assert await ledger(errors_down).by_name() is None


async def test_a_full_page_is_refused_as_truncated() -> None:
    events: list[tuple[int, str, Mapping[str, Any]]] = []
    page = [dict(HOURLY[0]) for _ in range(5)]
    led = ledger(served(hourly=page), events=events, row_limit=5)
    assert await led.by_name() is None
    assert events == [(logging.WARNING, lg.USAGE_TRUNCATED, {"endpoint": lg.ENDPOINT, "rows": 5, "cap": 5})]
    assert await ledger(served(hourly=page[:4]), row_limit=5).by_name() is not None


async def test_gap_fill_counts_against_the_cap() -> None:
    gaps = [{**HOURLY[3]} for _ in range(5)]  # all zero-count rows
    assert await ledger(served(hourly=gaps), row_limit=5).by_name() is None


def _hours(req: httpx.Request) -> float:
    q = _q(req)
    span = datetime.fromisoformat(q["toTimestamp"]) - datetime.fromisoformat(q["fromTimestamp"])
    return span.total_seconds() / 3600


def _hourly_only(handler: Handler, seen: list[httpx.Request]) -> Handler:
    """`handler` for the hour-bucketed query (recorded in `seen`); `served()` for the other two."""

    def handle(req: httpx.Request) -> httpx.Response:
        q = _q(req)
        if (q["timeDimension"] or {}).get("granularity") != "hour":
            return served()(req)
        seen.append(req)
        return handler(req)

    return handle


async def test_a_full_bucketed_page_is_read_as_two_halves_cut_on_a_bucket() -> None:
    seen: list[httpx.Request] = []
    events: list[tuple[int, str, Mapping[str, Any]]] = []

    def halves(req: httpx.Request) -> httpx.Response:
        if _hours(req) > 12:
            return httpx.Response(200, json={"data": [dict(HOURLY[3]) for _ in range(5)]})  # full, all gap-fill
        day = _q(req)["fromTimestamp"][:10]
        return httpx.Response(200, json={"data": [{**HOURLY[0], "time_dimension": f"{day} 09:00:00"}]})

    got = await ledger(_hourly_only(halves, seen), events=events, row_limit=5).by_name(hours=24)
    assert [(_q(r)["fromTimestamp"], _q(r)["toTimestamp"]) for r in seen] == [
        ("2026-03-03T12:00:00+00:00", "2026-03-04T12:00:00+00:00"),
        ("2026-03-03T12:00:00+00:00", "2026-03-03T23:59:59.999000+00:00"),  # bounds are inclusive
        ("2026-03-04T00:00:00+00:00", "2026-03-04T12:00:00+00:00"),
    ]
    assert got is not None and [(u.name, u.n, u.last_ts) for u in got] == [
        ("summarize", 8, datetime(2026, 3, 4, 9, tzinfo=UTC))
    ], "each half's bucket is counted once"
    assert events == [], "a page the halves could hold is a read, not a truncation"


async def test_a_page_still_full_after_the_last_halving_is_refused_once() -> None:
    seen: list[httpx.Request] = []
    events: list[tuple[int, str, Mapping[str, Any]]] = []
    full = httpx.Response(200, json={"data": [dict(HOURLY[0]) for _ in range(5)]})
    led = ledger(_hourly_only(lambda _req: full, seen), events=events, row_limit=5)
    assert await led.by_name(hours=24 * 30) is None
    assert len(seen) == lg.MAX_SPLITS + 1, "the older half is refused first; the newer is never asked"
    assert events == [(logging.WARNING, lg.USAGE_TRUNCATED, {"endpoint": lg.ENDPOINT, "rows": 5, "cap": 5})]


async def test_a_half_that_cannot_be_read_makes_the_whole_window_unreadable() -> None:
    seen: list[httpx.Request] = []

    def newer_half_down(req: httpx.Request) -> httpx.Response:
        if _hours(req) > 12:
            return httpx.Response(200, json={"data": [dict(HOURLY[0]) for _ in range(5)]})
        if _q(req)["fromTimestamp"].startswith("2026-03-04"):
            return httpx.Response(503, json={"message": "down"})
        return httpx.Response(200, json={"data": [HOURLY[0]]})

    assert await ledger(_hourly_only(newer_half_down, seen), row_limit=5).by_name(hours=24) is None
    assert len(seen) == 3


async def test_a_full_page_with_no_time_bucket_is_still_refused() -> None:
    def errors_full(req: httpx.Request) -> httpx.Response:
        if len(_q(req)["filters"]) > 1:
            return httpx.Response(200, json={"data": [dict(ERRORS[0]) for _ in range(5)]})
        return served()(req)

    events: list[tuple[int, str, Mapping[str, Any]]] = []
    assert await ledger(errors_full, events=events, row_limit=5).by_name() is None
    assert [e[1] for e in events] == [lg.USAGE_TRUNCATED]


@pytest.mark.parametrize(
    ("start", "end", "granularity", "cut"),
    [
        ((4, 9, 20), (4, 12, 50), "hour", (4, 11, 0)),  # the boundary at or before the middle
        ((4, 9, 20), (4, 9, 50), "hour", None),  # one bucket holds no boundary
        ((4, 9, 0), (4, 10, 59), "hour", (4, 10, 0)),  # none at or before the middle: the next one
        ((4, 9, 0), (4, 11, 0), "hour", (4, 10, 0)),
        ((1, 6, 0), (4, 6, 0), "day", (2, 0, 0)),
        ((4, 9, 0, 10), (4, 9, 3, 10), "minute", (4, 9, 1)),
    ],
)
def test_the_cut_is_a_bucket_boundary_inside_the_window(
    start: tuple[int, ...], end: tuple[int, ...], granularity: str, cut: tuple[int, ...] | None
) -> None:
    def at(t: tuple[int, ...]) -> datetime:
        return datetime(2026, 3, *t, tzinfo=UTC)

    assert lg._cut((at(start), at(end)), granularity) == (at(cut) if cut else None)


async def test_a_read_past_its_budget_is_unreadable_and_says_why() -> None:
    async def slow(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return served()(req)

    events: list[tuple[int, str, Mapping[str, Any]]] = []
    led = ledger(slow, events=events, read_budget_s=0.05)
    assert await led.by_name() is None
    assert await led.by_day() is None
    assert await led.last_call() == LastCall(readable=False)
    assert [(ev, f["error"]) for _lvl, ev, f in events] == [
        (lg.USAGE_READ_FAILED, "TimeoutError: read budget 0.05s exceeded")
    ] * 3
    assert await ledger(slow, read_budget_s=30).by_name() is not None, "the same server inside the budget is a read"
    assert await ledger(slow).by_name() is not None, "no budget set: no bound"


async def test_an_empty_window_is_read_as_empty_not_unreadable() -> None:
    led = ledger(served(hourly=[], daily=[], priced=[]))
    assert await led.by_name() == []
    assert await led.by_day() == []


async def test_a_failed_priced_read_counts_every_call_unpriced() -> None:
    got = await ledger(served(priced=httpx.Response(500))).by_name()
    assert got is not None
    assert [(u.name, u.n, u.n_unpriced) for u in got] == [("summarize", 6, 6), ("classify", 3, 3)]


async def test_by_day_keeps_unknown_sides_unknown() -> None:
    no_sides = [{k: v for k, v in r.items() if k not in ("sum_inputTokens", "sum_outputTokens")} for r in DAILY]
    got = await ledger(served(daily=DAILY)).by_day()
    assert got == [
        DaySpend(date(2026, 3, 4), "model-a", "summarize", 2, 50, 40, 10, pytest.approx(0.01), 2, 0),  # min(2, 8 - 5)
        DaySpend(
            date(2026, 3, 3), "model-a", "summarize", 6, 600, 500, 100, pytest.approx(0.06), 3, 0
        ),  # min(6, 8 - 5)
    ]
    bare = await ledger(served(daily=no_sides)).by_day()
    assert bare is not None and {(d.input_tokens, d.output_tokens) for d in bare} == {(None, None)}


async def test_last_call_is_the_newest_minute_with_a_call() -> None:
    assert await ledger(served()).last_call() == LastCall(True, datetime(2026, 3, 4, 11, 58, tzinfo=UTC))


async def test_last_call_on_an_empty_window_is_readable_and_none() -> None:
    def empty(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"time_dimension": "2026-03-04 11:00:00", "count_count": 0}]})

    assert await ledger(empty).last_call() == LastCall(True, None)


async def test_a_value_no_fold_can_hold_is_unreadable_not_a_crash() -> None:
    events: list[tuple[int, str, Mapping[str, Any]]] = []
    bad = [{**HOURLY[0], "sum_totalTokens": "inf"}]
    assert await ledger(served(hourly=bad), events=events).by_name() is None
    assert await ledger(served(daily=[{**DAILY[0], "sum_totalTokens": "nan"}])).by_day() is None
    assert [e[1] for e in events] == [lg.USAGE_READ_FAILED]


async def test_unparseable_numbers_and_buckets_degrade_per_field() -> None:
    odd = [{**HOURLY[0], "sum_totalCost": "n/a", "time_dimension": "not-a-time"}]
    got = await ledger(served(hourly=odd)).by_name()
    assert got is not None and (got[0].cost_usd, got[0].last_ts) == (0.0, None)


async def test_a_hook_that_raises_does_not_break_the_read(caplog: pytest.LogCaptureFixture) -> None:
    def boom(lvl: int, ev: str, f: Mapping[str, Any]) -> None:
        raise RuntimeError("hook down")

    api = AsyncLangfuseAPI(
        base_url="http://ledger.test",
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(FAILURES["http_500"])),
    )
    with caplog.at_level(logging.WARNING, logger="llm_ports.adapters.langfuse.ledger"):
        assert await LangfuseUsageLedger(api, on_event=boom).by_name() is None
    assert "llm_hook_failed" in caplog.text


async def test_the_default_clock_is_utc_now() -> None:
    seen: list[dict[str, Any]] = []

    def recorder(req: httpx.Request) -> httpx.Response:
        seen.append(_q(req))
        return served()(req)

    api = AsyncLangfuseAPI(
        base_url="http://ledger.test", httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(recorder))
    )
    await LangfuseUsageLedger(api).last_call(hours=1)
    end = datetime.fromisoformat(seen[0]["toTimestamp"])
    assert end.tzinfo is not None and abs((datetime.now(UTC) - end).total_seconds()) < 60


@pytest.mark.parametrize("field", ["sum_totalCost", "count_count", "avg_latency"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
async def test_a_non_finite_value_makes_the_read_unreadable_never_a_passing_sum(field: str, value: str) -> None:
    # A nan cost compares False against every cap and a nan count would drop the row as gap fill.
    bad = [{**HOURLY[0], field: value}, *HOURLY[1:]]
    assert await ledger(served(hourly=bad)).by_name() is None


async def test_a_non_finite_priced_count_degrades_like_any_unreadable_read() -> None:
    priced = [{**PRICED[0], "count_count": "nan"}]
    got = await ledger(served(priced=priced)).by_name()
    assert got is not None and [u.n_unpriced for u in got] == [6, 3]  # priced unreadable: all unpriced


@pytest.mark.parametrize("hours", [1e12, float("nan")])
async def test_a_window_no_clock_can_hold_is_unreadable_not_a_raise(hours: float) -> None:
    led = ledger(served())
    assert await led.last_call(hours=hours) == LastCall(readable=False)
    assert await led.by_name(hours=hours) is None


async def test_a_clock_that_raises_is_unreadable_not_a_raise() -> None:
    def broken() -> datetime:
        raise RuntimeError("clock down")

    api = AsyncLangfuseAPI(
        base_url="http://ledger.test", httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(served()))
    )
    led = LangfuseUsageLedger(api, now=broken)
    assert (await led.last_call(), await led.by_name(), await led.by_day()) == (LastCall(False), None, None)
