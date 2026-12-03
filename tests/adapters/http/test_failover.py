"""FailoverTransport: an unreachable primary fails over once, counted; the turn stays on the fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest

from llm_ports.adapters.http.failover import (
    FAILOVER_HOOK_FAILED,
    RESEND,
    STICKY,
    FailoverState,
    FailoverTransport,
    leg,
)

PRIMARY = "http://primary:4000"
FALLBACK = "http://fallback:8080"


class _Wire(httpx.AsyncBaseTransport):
    """Refuses the primary (connect error) unless `primary_up`; answers everything else 200."""

    def __init__(self, *, primary_up: bool = False, primary_exc: Exception | None = None) -> None:
        self.primary_up = primary_up
        self.primary_exc = primary_exc
        self.seen: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if request.url.host == "primary" and not self.primary_up:
            raise self.primary_exc or httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"ok": str(request.url)})


def _req(path: str = "/v1/chat/completions", **body: object) -> httpx.Request:
    return httpx.Request(
        "POST",
        PRIMARY + path,
        json={"model": "big", "messages": [], **body},
        headers={"Authorization": "Bearer k", "X-Api-Key": "k", "X-Trace": "t"},
    )


def _transport(wire: _Wire, counted: list[BaseException], **kw: object) -> FailoverTransport:
    return FailoverTransport(
        wire,
        primary=PRIMARY,
        fallback=lambda: FALLBACK,
        on_failover=counted.append,
        **kw,  # type: ignore[arg-type]
    )


async def test_an_unreachable_primary_fails_over_once_and_counts() -> None:
    wire, counted = _Wire(), []
    t = _transport(wire, counted)
    resp = await t.handle_async_request(_req())
    assert resp.status_code == 200
    assert [str(r.url) for r in wire.seen] == [PRIMARY + "/v1/chat/completions", FALLBACK + "/v1/chat/completions"]
    assert len(counted) == 1 and isinstance(counted[0], httpx.ConnectError)
    sent = wire.seen[1]
    assert leg(sent) == RESEND and leg(wire.seen[0]) is None
    assert "authorization" not in sent.headers and "x-api-key" not in sent.headers
    assert sent.headers["x-trace"] == "t"
    assert t.state.failed_over


async def test_a_failed_over_turn_stays_on_the_fallback_without_counting_again() -> None:
    wire, counted, state = _Wire(), [], FailoverState()
    await _transport(wire, counted, state=state).handle_async_request(_req())
    wire.seen.clear()
    await _transport(wire, counted, state=state).handle_async_request(_req())  # the turn's next round
    assert [r.url.host for r in wire.seen] == ["fallback"], "a dead primary is not re-tried per round"
    assert leg(wire.seen[0]) == STICKY
    assert len(counted) == 1


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("bad")])
async def test_only_an_unreachable_primary_fails_over(exc: Exception) -> None:
    wire, counted = _Wire(primary_exc=exc), []
    with pytest.raises(type(exc)):
        await _transport(wire, counted).handle_async_request(_req())
    assert counted == [] and [r.url.host for r in wire.seen] == ["primary"]


async def test_a_primary_answer_is_the_primarys_verdict() -> None:
    wire, counted = _Wire(primary_up=True), []
    resp = await _transport(wire, counted).handle_async_request(_req())
    assert resp.status_code == 200 and counted == [] and len(wire.seen) == 1


@pytest.mark.parametrize("fallback", ["", PRIMARY, PRIMARY + "/"])
async def test_nowhere_to_fail_over_reraises_uncounted(fallback: str) -> None:
    wire, counted = _Wire(), []
    t = FailoverTransport(wire, primary=PRIMARY, fallback=lambda: fallback, on_failover=counted.append)
    with pytest.raises(httpx.ConnectError):
        await t.handle_async_request(_req())
    assert counted == [] and not t.state.failed_over


def test_the_counter_is_required() -> None:
    with pytest.raises(TypeError):
        FailoverTransport(_Wire(), primary=PRIMARY, fallback=lambda: FALLBACK)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        FailoverTransport(_Wire(), primary=PRIMARY, fallback=lambda: FALLBACK, on_failover=None)  # type: ignore[arg-type]


async def test_a_raising_counter_never_breaks_the_call_and_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    def boom(_exc: BaseException) -> None:
        raise RuntimeError("counter down")

    t = FailoverTransport(_Wire(), primary=PRIMARY, fallback=lambda: FALLBACK, on_failover=boom)
    with caplog.at_level(logging.ERROR, logger="llm_ports.adapters.http.failover"):
        resp = await t.handle_async_request(_req())
    assert resp.status_code == 200
    assert FAILOVER_HOOK_FAILED in caplog.text and "counter down" in caplog.text


async def test_rewrite_body_edits_every_fallback_leg_and_the_path_prefix_is_kept() -> None:
    wire, counted, state = _Wire(), [], FailoverState()

    def small(body: dict[str, object]) -> dict[str, object]:
        return {**body, "model": "small"}

    t = FailoverTransport(
        wire,
        primary=PRIMARY + "/api",
        fallback=lambda: FALLBACK,
        on_failover=counted.append,
        state=state,
        rewrite_body=small,
    )
    await t.handle_async_request(_req("/api/v1/chat/completions"))
    await t.handle_async_request(_req("/api/v1/chat/completions?x=1"))
    fb = [r for r in wire.seen if r.url.host == "fallback"]
    assert [str(r.url) for r in fb] == [FALLBACK + "/v1/chat/completions", FALLBACK + "/v1/chat/completions?x=1"]
    assert [json.loads(r.content)["model"] for r in fb] == ["small", "small"]


async def test_a_non_json_body_is_sent_unchanged() -> None:
    wire, counted = _Wire(), []
    t = FailoverTransport(
        wire, primary=PRIMARY, fallback=lambda: FALLBACK, on_failover=counted.append, rewrite_body=lambda b: {}
    )
    await t.handle_async_request(httpx.Request("POST", PRIMARY + "/x", content=b"raw"))
    assert wire.seen[1].content == b"raw"


async def test_aclose_closes_the_wire() -> None:
    closed: list[bool] = []

    class _W(_Wire):
        async def aclose(self) -> None:
            closed.append(True)

    await FailoverTransport(_W(), primary=PRIMARY, fallback=lambda: "", on_failover=lambda e: None).aclose()
    assert closed == [True]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/api", FALLBACK + "/pre"),
        ("/api?x=1", FALLBACK + "/pre?x=1"),
        ("/api/v1/x", FALLBACK + "/pre/v1/x"),
        ("/apiv2/x", FALLBACK + "/pre/apiv2/x"),  # a near miss is not under the prefix: kept whole
        ("/other/x", FALLBACK + "/pre/other/x"),
    ],
)
async def test_the_primary_prefix_is_cut_only_on_a_segment_boundary(path: str, expected: str) -> None:
    wire, counted = _Wire(), []
    t = FailoverTransport(
        wire, primary=PRIMARY + "/api", fallback=lambda: FALLBACK + "/pre", on_failover=counted.append
    )
    await t.handle_async_request(_req(path))
    (fb,) = [r for r in wire.seen if r.url.host == "fallback"]
    assert str(fb.url) == expected


async def test_a_connect_timeout_fails_over_too() -> None:
    wire, counted = _Wire(primary_exc=httpx.ConnectTimeout("slow")), []
    resp = await _transport(wire, counted).handle_async_request(_req())
    assert resp.status_code == 200 and [type(e) for e in counted] == [httpx.ConnectTimeout]


async def test_a_streamed_body_fails_over_with_one_framing_and_no_primary_sni() -> None:
    async def body() -> AsyncIterator[bytes]:
        yield b'{"model":'
        yield b'"big"}'

    wire, counted = _Wire(), []
    req = httpx.Request("POST", PRIMARY + "/x", content=body(), extensions={"sni_hostname": "primary"})
    await _transport(wire, counted).handle_async_request(req)
    fb = wire.seen[1]
    assert "transfer-encoding" not in fb.headers and fb.headers["content-length"] == str(len(fb.content))
    assert "sni_hostname" not in fb.extensions and leg(fb) == RESEND


async def test_composed_over_a_recording_transport_each_leg_is_its_own_session() -> None:
    from llm_ports.adapters.http.recording import CallOutcome, RecordingTransport

    legs: list[str | None] = []
    outcomes: list[CallOutcome] = []

    @asynccontextmanager
    async def session(request: httpx.Request, streamed: bool) -> AsyncIterator[Callable[[CallOutcome], None]]:
        legs.append(leg(request))
        yield outcomes.append

    wire, counted = _Wire(), []
    t = FailoverTransport(
        RecordingTransport(wire, session=session),
        primary=PRIMARY,
        fallback=lambda: FALLBACK,
        on_failover=counted.append,
    )
    await t.handle_async_request(_req())
    await t.handle_async_request(_req())
    assert legs == [None, RESEND, STICKY], "the dead primary leg is a session too"
    assert [o.status for o in outcomes] == [200, 200] and len(counted) == 1


async def test_custom_drop_headers_add_to_the_defaults_never_replace_them() -> None:
    wire, counted = _Wire(), []
    await _transport(wire, counted, drop_headers=frozenset({"X-Trace"})).handle_async_request(_req())
    fb = wire.seen[1]
    assert "x-trace" not in fb.headers and "authorization" not in fb.headers and "x-api-key" not in fb.headers
