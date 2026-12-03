"""`RecordingTransport`: one consumer record per wire request, held open for as long as the call is.

A consumer that books every model call (a ledger row, a lease on a busy local server, a span) needs
three things the transport is the only place to see: when the request starts, when the call is
really over, and what it reported. For a plain reply those coincide with the response. For a
streamed reply (an OpenAI-shaped request whose JSON body says `"stream": true`) they do not: the
server is busy until the last chunk, and the token counts arrive in the stream's own `usage`
chunk. Buffering the stream to find out would turn real deltas back into one late lump.

So the consumer hands in a `Session`: an async context manager opened per request that yields a
`finish(outcome)` callback. This transport opens it, sends, and calls `finish` with a
`CallOutcome` before the session exits:

- A plain reply is read fully (`aread`) inside the session, so a discarded error reply never
  leaks a connection; its `usage` is read from the JSON body.
- A streamed 2xx reply is handed up as it arrives. Its session is held by a helper task (so the
  session's context never leaks into the caller's task) until the body is closed, the read
  breaks, or `stream_hold_s(request)` passes, whichever is first; the outcome carries the last
  `usage` chunk seen, or the error.
- A streamed error reply is small JSON: it is read and finished like a plain one.

`phase_bound_s` is the bound a request declares through its httpx phase timeouts, a natural
`stream_hold_s` and a natural expiry for a consumer's record.

Invariants:
    - `finish` is called exactly once per session that exits normally. A plain request whose send
      raises propagates the exception through its session instead (the session's exit sees it);
      a streamed one, whose session lives in the helper task, is finished with the error.
    - `usage` is None when the reply carried none, never `{}` or zeros.
    - A raising `finish` never breaks the call; the stdlib logger of this module receives
      `recording_finish_failed`. Likewise a session whose EXIT raises once the reply is in hand
      (its record failed to close) is logged as `recording_session_failed` on both paths and never
      breaks the call; a session that fails to OPEN fails the call, before anything is sent.
    - A caller cancelled while its streamed session is still opening releases the session at
      once, finished with the error, never held to `stream_hold_s`.
    - A stream whose read breaks or is cancelled inside a read finishes with that error, never as
      a completed call; a consumer that simply stops reading and closes the body is a completed
      call. A consumer cancelled BETWEEN reads (busy with a chunk it already has) is the latter:
      nothing broke the read, so its close reads as completed.
    - No retry: each wire request is its own session.

The session's contract: on a failing send it must let the send's exception through unchanged. A
session exit that raises its own error replaces it (a transport above, such as `FailoverTransport`,
then sees that error, not the connect error it fails over on), and one that suppresses it leaves the
call with no response; neither is caught here.

Rationale: ADR-0055.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any

from llm_ports._extras import extra

with extra("http"):
    import httpx

#: Seconds a streamed session is held when `stream_hold_s` is not given.
STREAM_HOLD_S = 900.0
#: Event: the consumer's `finish` raised; the call went on unrecorded.
FINISH_FAILED = "recording_finish_failed"
#: Event: the consumer's session raised on exit after the reply; the call went on, its record unclosed.
SESSION_FAILED = "recording_session_failed"
#: The httpx phase timeouts `phase_bound_s` sums.
PHASES: tuple[str, ...] = ("pool", "connect", "write", "read")

_LOGGER = logging.getLogger("llm_ports.adapters.http.recording")
_ERR_CAP = 300


@dataclass(frozen=True, slots=True)
class CallOutcome:
    """What one wire request came to.

    Attributes:
        status: The reply's status; None when no reply arrived.
        usage: The reply's `usage` object (the JSON body's, or a stream's last usage chunk); None
            when it carried none.
        error: Why the call failed (`HTTP <status>`, a broken stream read, a stream held past its
            bound); None for a 2xx call that completed.
        response: The reply, fully read, when it was an error (for the consumer to classify);
            None otherwise.
        streamed: Whether the request asked for a stream (its session was held by the helper task).
    """

    status: int | None
    usage: Mapping[str, Any] | None
    error: str | None
    response: httpx.Response | None
    streamed: bool


#: Opens the consumer's record for one request (`streamed` says which path it takes) and yields
#: the `finish(outcome)` callback.
Session = Callable[[httpx.Request, bool], AbstractAsyncContextManager[Callable[[CallOutcome], None]]]


def phase_bound_s(request: httpx.Request) -> float | None:
    """The request's httpx phase timeouts back to back: the longest one wire request can take.

    Args:
        request: The request (its `timeout` extension).

    Returns:
        The sum, rounded to 0.1 s; None when any phase is unbounded. `read` is the gap between body
        chunks, not a total, so a stream can outlive it. Never raises.
    """
    t = request.extensions.get("timeout") or {}
    per: list[float] = []
    for k in PHASES:
        v = t.get(k)
        if v is None:
            return None
        per.append(float(v))
    return float(round(sum(per), 1))


def is_stream_request(request: httpx.Request) -> bool:
    """Whether the request's JSON body asks for a streamed reply (`"stream": true`).

    Args:
        request: A request whose body has been read.

    Returns:
        True for `"stream": true`; False for anything else, an unreadable body included. Never raises.
    """
    try:
        body = json.loads(request.content or b"{}")
    except (ValueError, httpx.RequestNotRead):
        return False
    return isinstance(body, dict) and body.get("stream") is True


def body_usage(resp: httpx.Response) -> Mapping[str, Any] | None:
    """The `usage` object of a read JSON reply, or None. Never raises.

    Args:
        resp: A read response.

    Returns:
        The usage mapping, or None when the body has none or is not JSON.
    """
    try:
        body = resp.json()
    except Exception:
        return None
    usage = body.get("usage") if isinstance(body, dict) else None
    return usage if isinstance(usage, dict) else None


def sse_usage(line: bytes) -> Mapping[str, Any] | None:
    """The `usage` object of one SSE `data:` line, or None; a malformed line is not a failure.

    Args:
        line: One stripped line of the stream.

    Returns:
        The usage mapping, or None. Never raises.
    """
    if not line.startswith(b"data:") or b'"usage"' not in line:
        return None
    try:
        usage = json.loads(line[5:].strip()).get("usage")
    except (ValueError, AttributeError):
        return None
    return usage if isinstance(usage, dict) else None


def _session_failed(exc: BaseException) -> None:
    _LOGGER.error("%s %s", SESSION_FAILED, {"error": f"{type(exc).__name__}: {exc}"[:_ERR_CAP]})


async def _drain(holder: asyncio.Task[None]) -> None:
    """Wait for a held session to exit; its exit error is logged, never raised into the call."""
    try:
        await asyncio.shield(holder)
    except asyncio.CancelledError:
        holder.add_done_callback(_reap)  # the session still exits; its error is still logged
        raise
    except Exception as exc:
        _session_failed(exc)


def _reap(holder: asyncio.Task[None]) -> None:
    """Done-callback for a holder nobody awaits: retrieve and log its error."""
    if not holder.cancelled() and (exc := holder.exception()) is not None:
        _session_failed(exc)


def _finish(finish: Callable[[CallOutcome], None], outcome: CallOutcome) -> None:
    try:
        finish(outcome)
    except Exception as exc:
        _LOGGER.error("%s %s", FINISH_FAILED, {"error": f"{type(exc).__name__}: {exc}"[:_ERR_CAP]})


class _HeldStream(httpx.AsyncByteStream):
    """A streamed body passed through chunk by chunk; closing it releases the held session."""

    def __init__(
        self, inner: httpx.AsyncByteStream, done: asyncio.Event, seen: dict[str, Any], holder: asyncio.Task[None]
    ) -> None:
        self._inner = inner
        self._done = done
        self._seen = seen
        self._holder = holder
        self._tail = b""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._inner:
                lines = (self._tail + chunk).split(b"\n")
                self._tail = lines.pop()
                for line in lines:
                    if (usage := sse_usage(line.strip())) is not None:
                        self._seen["usage"] = usage
                yield chunk
        except GeneratorExit:
            raise  # the consumer stopped reading: not a broken stream
        except BaseException as exc:  # a broken read, or the reader cancelled mid-stream
            self._seen["error"] = f"stream: {type(exc).__name__}: {exc}"[:_ERR_CAP]
            raise

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._done.set()
            await _drain(self._holder)  # the record must never break the call


class RecordingTransport(httpx.AsyncBaseTransport):
    """An httpx transport that opens the consumer's `Session` around every request it sends.

    Args:
        inner: The transport below; None = `httpx.AsyncHTTPTransport()`.
        session: Opens the record for one request.
        stream_hold_s: The longest a streamed session is held, per request; None = `STREAM_HOLD_S`.
    """

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport | None = None,
        *,
        session: Session,
        stream_hold_s: Callable[[httpx.Request], float] | None = None,
    ) -> None:
        """Bind the inner transport, the session opener and the stream bound."""
        self._inner = inner or httpx.AsyncHTTPTransport()
        self._session = session
        self._hold_s = stream_hold_s or (lambda _r: STREAM_HOLD_S)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Send `request` inside its session.

        Args:
            request: The request.

        Returns:
            The response; a streamed 2xx reply's body is passed through as it arrives.

        Raises:
            httpx.HTTPError: Whatever the inner transport raises (after the session saw it).
        """
        await request.aread()
        if is_stream_request(request):
            return await self._streamed(request)
        resp: httpx.Response | None = None
        finished = False
        try:
            async with self._session(request, False) as finish:
                resp = await self._inner.handle_async_request(request)
                await resp.aread()
                failed = resp.status_code >= 400
                _finish(
                    finish,
                    CallOutcome(
                        status=resp.status_code,
                        usage=body_usage(resp),
                        error=f"HTTP {resp.status_code}" if failed else None,
                        response=resp if failed else None,
                        streamed=False,
                    ),
                )
                finished = True
        except Exception as exc:
            if not finished or resp is None:
                raise  # the session failed to open, or the send or read failed: the call's own error
            _session_failed(exc)
        return resp

    async def _streamed(self, request: httpx.Request) -> httpx.Response:
        hold_s = float(self._hold_s(request))
        opened: asyncio.Future[Callable[[CallOutcome], None]] = asyncio.get_running_loop().create_future()
        done = asyncio.Event()
        seen: dict[str, Any] = {}

        async def hold() -> None:
            async with self._session(request, True) as finish:
                opened.set_result(finish)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(done.wait(), timeout=hold_s)
                if not done.is_set():
                    seen.setdefault("error", f"stream not closed within {hold_s:g}s")
                _finish(
                    finish,
                    CallOutcome(
                        status=seen.get("status"),
                        usage=seen.get("usage"),
                        error=seen.get("error"),
                        response=seen.get("response"),
                        streamed=True,
                    ),
                )

        holder = asyncio.create_task(hold())
        waits: set[asyncio.Future[Any]] = {opened, holder}
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        except BaseException as exc:  # cancelled while the session opens: release it, never hold it
            seen["error"] = f"{type(exc).__name__} before send"
            done.set()
            holder.add_done_callback(_reap)
            raise
        if holder.done() and not opened.done():
            holder.result()  # the session failed to open: its error is the call's
        try:
            resp = await self._inner.handle_async_request(request)
        except BaseException as exc:
            seen["error"] = f"{type(exc).__name__}: {exc}"[:_ERR_CAP]
            await self._release(done, holder)
            raise
        seen["status"] = resp.status_code
        if resp.status_code >= 400:
            try:
                await resp.aread()
            except BaseException as exc:
                seen["error"] = f"HTTP {resp.status_code}; read: {type(exc).__name__}: {exc}"[:_ERR_CAP]
                await self._release(done, holder)
                raise
            seen["error"] = f"HTTP {resp.status_code}"
            seen["response"] = resp
            await self._release(done, holder)
            return resp
        stream = _HeldStream(resp.stream, done, seen, holder)  # type: ignore[arg-type]  # an async inner transport's stream is async
        return httpx.Response(
            resp.status_code, headers=resp.headers, stream=stream, extensions=resp.extensions, request=request
        )

    @staticmethod
    async def _release(done: asyncio.Event, holder: asyncio.Task[None]) -> None:
        done.set()
        await _drain(holder)

    async def aclose(self) -> None:
        """Close the inner transport."""
        await self._inner.aclose()


__all__ = [
    "FINISH_FAILED",
    "PHASES",
    "SESSION_FAILED",
    "STREAM_HOLD_S",
    "CallOutcome",
    "RecordingTransport",
    "Session",
    "body_usage",
    "is_stream_request",
    "phase_bound_s",
    "sse_usage",
]
