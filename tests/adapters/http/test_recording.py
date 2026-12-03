"""RecordingTransport: one session per wire request, finished once, held until a stream closes."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import httpx
import pytest

from llm_ports.adapters.http.recording import (
    FINISH_FAILED,
    SESSION_FAILED,
    CallOutcome,
    RecordingTransport,
    body_usage,
    is_stream_request,
    phase_bound_s,
    sse_usage,
)

URL = "http://server/v1/chat/completions"
USAGE = {"prompt_tokens": 3, "completion_tokens": 5}


class _Book:
    """A session opener that records the event order and every outcome."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.outcomes: list[CallOutcome] = []
        self.exited_with: list[type[BaseException] | None] = []

    @asynccontextmanager
    async def session(self, request: httpx.Request, streamed: bool) -> AsyncIterator[Callable[[CallOutcome], None]]:
        self.events.append(f"open:{'stream' if streamed else 'plain'}")
        try:
            yield self.outcomes.append
        except BaseException as exc:
            self.exited_with.append(type(exc))
            raise
        else:
            self.exited_with.append(None)
        finally:
            self.events.append("close")


def _req(stream: bool = False, **ext: object) -> httpx.Request:
    body = {"model": "m", "messages": [], **({"stream": True} if stream else {})}
    return httpx.Request("POST", URL, json=body, extensions=ext)


def _sse(*chunks: dict[str, object]) -> bytes:
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"


async def test_a_plain_reply_is_read_inside_its_session_and_finished_with_usage() -> None:
    book = _Book()
    t = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(200, json={"usage": USAGE})), session=book.session
    )
    resp = await t.handle_async_request(_req())
    assert resp.status_code == 200 and json.loads(resp.content)["usage"] == USAGE
    assert book.events == ["open:plain", "close"]
    (o,) = book.outcomes
    assert (o.status, o.usage, o.error, o.response, o.streamed) == (200, USAGE, None, None, False)


async def test_no_usage_is_none_never_zeros() -> None:
    book = _Book()
    t = RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, json={"x": 1})), session=book.session)
    await t.handle_async_request(_req())
    assert book.outcomes[0].usage is None


async def test_an_error_reply_finishes_failed_with_the_read_response() -> None:
    book = _Book()
    t = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(429, json={"error": "budget"})), session=book.session
    )
    resp = await t.handle_async_request(_req())
    assert resp.status_code == 429
    (o,) = book.outcomes
    assert o.error == "HTTP 429" and o.response is resp and o.response.json() == {"error": "budget"}


async def test_a_plain_send_that_raises_propagates_through_the_session() -> None:
    def boom(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    book = _Book()
    t = RecordingTransport(httpx.MockTransport(boom), session=book.session)
    with pytest.raises(httpx.ConnectError):
        await t.handle_async_request(_req())
    assert book.outcomes == [] and book.exited_with == [httpx.ConnectError]


async def test_a_stream_is_passed_up_and_its_session_held_until_the_body_closes() -> None:
    book = _Book()
    body = _sse({"choices": [{"delta": {"content": "hi"}}]}, {"choices": [], "usage": USAGE})
    t = RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, content=body)), session=book.session)
    resp = await t.handle_async_request(_req(stream=True))
    await asyncio.sleep(0)
    assert book.events == ["open:stream"], "the session stays open while the body is unread"
    got = b"".join([c async for c in resp.aiter_raw()])
    assert got == body
    await resp.aclose()
    assert book.events == ["open:stream", "close"]
    (o,) = book.outcomes
    assert (o.status, o.usage, o.error, o.streamed) == (200, USAGE, None, True)


async def test_a_stream_never_closed_is_finished_failed_at_its_bound() -> None:
    book = _Book()
    t = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(200, content=_sse({"choices": []}))),
        session=book.session,
        stream_hold_s=lambda r: 0.05,
    )
    await t.handle_async_request(_req(stream=True))  # the caller drops the body
    for _ in range(50):
        if book.outcomes:
            break
        await asyncio.sleep(0.01)
    (o,) = book.outcomes
    assert o.error == "stream not closed within 0.05s"


async def test_a_broken_stream_read_finishes_with_the_error() -> None:
    class _Broken(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: {}\n\n"
            raise httpx.ReadError("reset")

    book = _Book()
    t = RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, stream=_Broken())), session=book.session)
    resp = await t.handle_async_request(_req(stream=True))
    with pytest.raises(httpx.ReadError):
        async for _ in resp.aiter_raw():
            pass
    await resp.aclose()
    assert book.outcomes[0].error == "stream: ReadError: reset"


async def test_a_streamed_error_reply_is_read_and_finished_failed() -> None:
    book = _Book()
    t = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(503, json={"error": "down"})), session=book.session
    )
    resp = await t.handle_async_request(_req(stream=True))
    assert resp.status_code == 503 and resp.json() == {"error": "down"}
    assert book.events == ["open:stream", "close"]
    assert book.outcomes[0].error == "HTTP 503" and book.outcomes[0].response is not None


async def test_a_streamed_send_that_raises_finishes_with_the_error_and_reraises() -> None:
    def boom(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    book = _Book()
    t = RecordingTransport(httpx.MockTransport(boom), session=book.session)
    with pytest.raises(httpx.ConnectError):
        await t.handle_async_request(_req(stream=True))
    assert book.outcomes[0].error == "ConnectError: refused" and book.outcomes[0].status is None
    assert book.exited_with == [None]


async def test_a_session_that_fails_to_open_fails_the_streamed_call() -> None:
    @asynccontextmanager
    async def broken(_r: httpx.Request, _s: bool) -> AsyncIterator[Callable[[CallOutcome], None]]:
        if _r is not None:  # always: the session dies before it yields
            raise RuntimeError("ledger down")
        yield lambda o: None  # pragma: no cover

    sent: list[httpx.Request] = []
    t = RecordingTransport(httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200)), session=broken)
    with pytest.raises(RuntimeError):
        await t.handle_async_request(_req(stream=True))
    assert sent == []


async def test_a_raising_finish_never_breaks_the_call_and_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    @asynccontextmanager
    async def session(_r: httpx.Request, _s: bool) -> AsyncIterator[Callable[[CallOutcome], None]]:
        def finish(_o: CallOutcome) -> None:
            raise RuntimeError("book full")

        yield finish

    t = RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, json={})), session=session)
    with caplog.at_level(logging.ERROR, logger="llm_ports.adapters.http.recording"):
        resp = await t.handle_async_request(_req())
    assert resp.status_code == 200 and FINISH_FAILED in caplog.text and "book full" in caplog.text


def test_phase_bound_sums_the_phases_or_is_none_when_any_is_unbounded() -> None:
    timed = httpx.Request("GET", URL, extensions={"timeout": {"pool": 1, "connect": 2, "write": 3, "read": 4.04}})
    assert phase_bound_s(timed) == 10.0
    half = httpx.Request("GET", URL, extensions={"timeout": {"pool": 1, "connect": 2, "write": 3, "read": None}})
    assert phase_bound_s(half) is None
    assert phase_bound_s(httpx.Request("GET", URL)) is None


def test_the_body_readers_never_raise() -> None:
    assert is_stream_request(_req(stream=True)) and not is_stream_request(_req())
    assert not is_stream_request(httpx.Request("POST", URL, content=b"not json"))
    assert body_usage(httpx.Response(200, content=b"<html>")) is None
    assert sse_usage(b'data: {"usage": {"prompt_tokens": 1}}') == {"prompt_tokens": 1}
    assert sse_usage(b"data: {broken usage") is None and sse_usage(b": keepalive") is None


async def test_aclose_closes_the_inner_transport() -> None:
    closed: list[bool] = []

    class _Inner(httpx.AsyncBaseTransport):
        async def aclose(self) -> None:
            closed.append(True)

    await RecordingTransport(_Inner(), session=_Book().session).aclose()
    assert closed == [True]


def _exit_raises(book: list[CallOutcome]) -> Callable[..., AbstractAsyncContextManager[Callable[[CallOutcome], None]]]:
    @asynccontextmanager
    async def session(_r: httpx.Request, _s: bool) -> AsyncIterator[Callable[[CallOutcome], None]]:
        yield book.append
        raise RuntimeError("ledger close failed")

    return session


@pytest.mark.parametrize("stream", [False, True])
async def test_a_session_exit_error_after_the_reply_is_logged_on_both_paths_never_breaks_the_call(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    book: list[CallOutcome] = []
    t = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(200, content=_sse({"usage": USAGE}))), session=_exit_raises(book)
    )
    with caplog.at_level(logging.ERROR, logger="llm_ports.adapters.http.recording"):
        resp = await t.handle_async_request(_req(stream=stream))
        await resp.aread()
        await resp.aclose()
    assert resp.status_code == 200 and len(book) == 1
    assert SESSION_FAILED in caplog.text and "ledger close failed" in caplog.text


async def test_a_plain_read_that_breaks_is_the_calls_error_not_a_session_failure() -> None:
    class _Broken(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            if self is not None:  # always: the read breaks before any byte
                raise httpx.ReadError("reset")
            yield b""  # pragma: no cover

    book = _Book()
    t = RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, stream=_Broken())), session=book.session)
    with pytest.raises(httpx.ReadError):
        await t.handle_async_request(_req())
    assert book.outcomes == [] and book.exited_with == [httpx.ReadError]


async def test_a_caller_cancelled_while_the_session_opens_releases_it_at_once() -> None:
    book: list[CallOutcome] = []
    opened = asyncio.Event()

    @asynccontextmanager
    async def slow(_r: httpx.Request, _s: bool) -> AsyncIterator[Callable[[CallOutcome], None]]:
        await asyncio.sleep(0.1)
        opened.set()
        yield book.append

    sent: list[httpx.Request] = []
    t = RecordingTransport(
        httpx.MockTransport(lambda r: sent.append(r) or httpx.Response(200)), session=slow, stream_hold_s=lambda r: 30.0
    )
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(t.handle_async_request(_req(stream=True)), 0.02)
    await asyncio.wait_for(opened.wait(), 1.0)
    for _ in range(50):
        if book:
            break
        await asyncio.sleep(0.01)
    (o,) = book
    assert o.error == "CancelledError before send" and sent == [], "released at once, never held 30s"


async def test_a_streamed_error_reply_whose_read_breaks_is_released_with_that_error() -> None:
    class _Broken(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            if self is not None:  # always: the read breaks before any byte
                raise httpx.ReadError("reset")
            yield b""  # pragma: no cover

    book = _Book()
    t = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(503, stream=_Broken())),
        session=book.session,
        stream_hold_s=lambda r: 30.0,
    )
    with pytest.raises(httpx.ReadError):
        await t.handle_async_request(_req(stream=True))
    assert book.events == ["open:stream", "close"], "released at once, never held to the bound"
    assert book.outcomes[0].error == "HTTP 503; read: ReadError: reset"


async def test_a_stream_cancelled_mid_read_is_an_error_but_a_reader_that_stops_is_complete() -> None:
    gate = asyncio.Event()

    class _Slow(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices": []}\n\n'
            await gate.wait()
            yield b"data: [DONE]\n\n"

    book = _Book()
    t = RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, stream=_Slow())), session=book.session)
    resp = await t.handle_async_request(_req(stream=True))

    async def read_all() -> None:
        async for _ in resp.aiter_raw():
            pass

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(read_all(), 0.05)
    await resp.aclose()
    assert book.outcomes[0].error == "stream: CancelledError: "

    book2 = _Book()
    t2 = RecordingTransport(
        httpx.MockTransport(lambda r: httpx.Response(200, content=_sse({"choices": []}, {"usage": USAGE}))),
        session=book2.session,
    )
    resp2 = await t2.handle_async_request(_req(stream=True))
    async for _ in resp2.aiter_raw():
        break  # the consumer stops reading: not a broken stream
    await resp2.aclose()
    assert book2.outcomes[0].error is None
