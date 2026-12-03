"""LangfuseObservationFeed over the REAL SDK client (`AsyncLangfuseAPI`), mocked at the HTTP layer:
rows parse through the SDK's own response model from a payload shaped like a v4.63 server's
answer; unreadable is None, never `[]`; unpriced is None, never 0; filters ride the structured
`filter` param; the request budget is the feed's."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langfuse.api import AsyncLangfuseAPI

from llm_ports.adapters.langfuse import observations as ob
from llm_ports.adapters.langfuse.observations import LangfuseObservationFeed, Observation

NOW = datetime(2026, 10, 18, 23, 0, tzinfo=UTC)
Handler = Callable[[httpx.Request], httpx.Response]


def _obs(**over: Any) -> dict[str, Any]:
    o: dict[str, Any] = {
        "id": "obs-1",
        "traceId": "trace-1",
        "startTime": "2026-10-18T22:29:28.538Z",
        "endTime": "2026-10-18T22:30:10.551Z",
        "projectId": "p",
        "type": "GENERATION",
        "name": "summarise",
        "level": "DEFAULT",
        "statusMessage": "",
        "input": "x" * 1000,
        "output": "ok",
        "model": "small",
        "internalModelId": "m-1",
        "usageDetails": {"input": 1340, "output": 5755, "total": 7095},
        "costDetails": {"input": 0.001, "output": 0.002, "total": 0.003},
        "totalCost": 0.003,
        "metadata": {"provider": "local", "latency_ms": 42012},
    }
    o.update(over)
    return o


class _Server:
    def __init__(self, data: list[dict[str, Any]] | None = None, status: int = 200, body: Any = None) -> None:
        self.data, self.status, self.body = data or [], status, body
        self.requests: list[httpx.Request] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.status != 200:
            return httpx.Response(self.status, json={"message": "no"})
        if self.body is not None:
            return httpx.Response(200, content=self.body)
        return httpx.Response(200, json={"data": self.data, "meta": {"cursor": None}})

    def filters(self, i: int = -1) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = json.loads(self.requests[i].url.params["filter"])
        return out


def feed(
    server: Handler | None,
    *,
    major: int | None = 4,
    events: list[tuple[int, str, Mapping[str, Any]]] | None = None,
    **kw: Any,
) -> LangfuseObservationFeed:
    api = (
        None
        if server is None
        else AsyncLangfuseAPI(
            base_url="http://feed.test",
            username="pk",
            password="sk",
            httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
        )
    )

    async def server_major() -> int | None:
        return major

    hook = (lambda lvl, ev, f: events.append((lvl, ev, f))) if events is not None else None
    return LangfuseObservationFeed(lambda: api, server_major, now=lambda: NOW, on_event=hook, **kw)


async def test_a_generation_reads_into_an_observation_with_its_metadata_intact() -> None:
    rows = await feed(_Server([_obs()])).activity(hours=1, limit=10)
    assert rows is not None and len(rows) == 1
    r = rows[0]
    assert isinstance(r, Observation)
    assert (r.id, r.trace_id, r.name, r.model) == ("obs-1", "trace-1", "summarise", "small")
    assert (r.input_tokens, r.output_tokens, r.total_tokens, r.cost_usd) == (1340, 5755, 7095, 0.003)
    assert r.start_time == datetime(2026, 10, 18, 22, 29, 28, 538000, tzinfo=UTC)
    assert r.level == "DEFAULT" and r.status_message is None
    assert r.input_preview == "x" * ob.PREVIEW and r.output_preview == "ok"
    assert r.metadata == {"provider": "local", "latency_ms": 42012}


async def test_an_unmatched_model_is_unpriced_never_zero() -> None:
    rows = await feed(_Server([_obs(internalModelId=None, totalCost=0.0)])).activity(hours=1, limit=10)
    assert rows is not None and rows[0].cost_usd is None
    priced_free = await feed(_Server([_obs(totalCost=0.0)])).activity(hours=1, limit=10)
    assert priced_free is not None and priced_free[0].cost_usd == 0.0  # matched a model row: a real 0


async def test_filters_ride_the_structured_filter_param_and_the_budget_is_the_feeds() -> None:
    s = _Server()
    await feed(s, timeout_s=7).activity(
        hours=2, limit=9999, name="summarise", metadata={"provider": "cloud"}, errors_only=True
    )
    f = s.filters()
    assert {"type": "string", "column": "type", "operator": "=", "value": "GENERATION"} in f
    assert {"type": "datetime", "column": "startTime", "operator": ">=", "value": "2026-10-18T21:00:00+00:00"} in f
    assert {"type": "string", "column": "name", "operator": "=", "value": "summarise"} in f
    assert {"type": "stringObject", "column": "metadata", "key": "provider", "operator": "=", "value": "cloud"} in f
    assert {"type": "string", "column": "level", "operator": "=", "value": "ERROR"} in f
    req = s.requests[-1]
    assert req.url.params["limit"] == str(ob.MAX_LIMIT) and req.url.params["fields"] == ob.FIELDS
    assert len(s.requests) == 1  # max_retries=0: one attempt


async def test_no_filters_means_only_type_and_window() -> None:
    s = _Server()
    await feed(s).activity(hours=1, limit=0)
    assert [x["column"] for x in s.filters()] == ["type", "startTime"]
    assert s.requests[-1].url.params["limit"] == "1"


async def test_rows_leave_newest_first() -> None:
    old = _obs(id="a", startTime="2026-10-18T20:00:00Z")
    new = _obs(id="b", startTime="2026-10-18T22:00:00Z")
    rows = await feed(_Server([old, new])).activity(hours=5, limit=10)
    assert rows is not None and [r.id for r in rows] == ["b", "a"]


async def test_genuinely_no_calls_is_an_empty_list_not_none() -> None:
    assert await feed(_Server([])).activity(hours=1, limit=10) == []


@pytest.mark.parametrize("server", [_Server(status=500), _Server(status=401), _Server(body=b"not json")])
async def test_an_api_failure_is_unreadable_never_empty_and_says_so(server: _Server) -> None:
    events: list[tuple[int, str, Mapping[str, Any]]] = []
    assert await feed(server, events=events).activity(hours=1, limit=10) is None
    assert [e[1] for e in events] == [ob.FEED_READ_FAILED]
    assert events[0][2]["read"] == "activity"


@pytest.mark.parametrize("major", [3, None])
async def test_below_v4_or_an_unknown_version_is_unreadable_and_asks_nothing(major: int | None) -> None:
    s = _Server([_obs()])
    f = feed(s, major=major)
    assert await f.activity(hours=1, limit=10) is None
    assert await f.by_ids(["x"]) is None
    assert s.requests == []


async def test_no_client_is_unreadable() -> None:
    assert await feed(None).activity(hours=1, limit=10) is None


async def test_by_ids_with_no_ids_reads_nothing() -> None:
    s = _Server()
    assert await feed(s).by_ids([]) == []
    assert s.requests == []


async def test_by_ids_batches_an_any_of_id_filter_and_keeps_the_longer_preview() -> None:
    s = _Server([_obs(input="y" * 9000)])
    ids = [f"id{i}" for i in range(ob.IDS_PER_READ + 1)]
    rows = await feed(s).by_ids(ids, preview=6000)
    assert len(s.requests) == 2
    assert s.filters(0) == [{"type": "stringOptions", "column": "id", "operator": "any of", "value": ids[:100]}]
    assert s.filters(1)[0]["value"] == ids[100:]
    assert s.requests[1].url.params["limit"] == "1"
    assert rows is not None and len(rows) == 2 and rows[0].input_preview == "y" * 6000


async def test_by_ids_failure_is_unreadable_not_partial() -> None:
    events: list[tuple[int, str, Mapping[str, Any]]] = []
    assert await feed(_Server(status=503), events=events).by_ids(["a"]) is None
    assert events[0][2]["read"] == "by_ids"


async def test_a_raising_event_hook_never_breaks_the_read() -> None:
    def boom(level: int, event: str, fields: Mapping[str, Any]) -> None:
        raise RuntimeError("hook down")

    f = LangfuseObservationFeed(lambda: None, _four, on_event=boom)
    assert await f.activity(hours=1, limit=1) is None


async def _four() -> int:
    return 4
