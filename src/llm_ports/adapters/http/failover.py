"""`FailoverTransport`: when the primary endpoint is unreachable, re-send to a fallback, and say so.

A deployment that puts a gateway in front of a model server can keep serving when the gateway
itself is down by sending the same request straight to the server. That re-send is only safe as a
counted event: a fail-open nobody counts is a gateway outage that reads as health. So the counter
is a REQUIRED constructor argument (`on_failover`), never a default no-op.

Per request:

1. A turn that already failed over stays on the fallback (`FailoverState.failed_over`): re-trying
   a dead primary on every tool round of a turn would add a connect timeout per round.
2. Otherwise the request goes to the primary. Only an exception in `unreachable` (by default a
   connect error or connect timeout, raised before the primary saw the request) fails over. A
   status the primary answers, a read timeout, or a broken reply is the primary's verdict and
   comes back unchanged.
3. On failover, `on_failover(exc)` is called once, the state flips, and the same request is sent to
   the fallback base with the primary's path suffix. No fallback configured (an empty base), or a
   fallback equal to the primary, re-raises the original error.

A fallback request carries no credential header (`DROP_HEADERS`): the fallback is another trust
domain. Its path is the primary's path with the primary's own path prefix stripped (only on a path
segment boundary) under the fallback base; the query string travels with it, so a consumer that puts
a credential in the query must not fail over to a base it would not hand that credential to. Request
extensions travel too (timeouts, tracing), except the connection-level ones in `DROP_EXTENSIONS`. `rewrite_body` may edit a JSON-object body (a different model name on the fallback). The
request's `FAILOVER` extension says which leg it is: `RESEND` for the re-send of a request the
primary already received an attempt of, `STICKY` for a later request of a failed-over turn. A wire
below this transport reads it to tell a new call from a re-sent one.

Invariants:
    - Exactly one `on_failover` per failover; none for a sticky request or a primary answer.
    - A raising `on_failover` never breaks the call; the stdlib logger of this module receives
      `failover_hook_failed` with the error line, so the count is lost loudly, never silently.
    - The primary's exception is re-raised unchanged when there is nowhere to fail over to.

Rationale: ADR-0055.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from llm_ports._extras import extra

with extra("http"):
    import httpx

#: The extension key naming a fallback leg (`RESEND` or `STICKY`).
FAILOVER = "llm_ports.failover"
#: A re-send of a request the primary already received an attempt of.
RESEND = "resend"
#: A later request of a turn that already failed over.
STICKY = "sticky"
#: Errors that mean the primary never saw the request.
UNREACHABLE: tuple[type[BaseException], ...] = (httpx.ConnectError, httpx.ConnectTimeout)
#: Headers never forwarded to the fallback (credentials, and framing httpx recomputes).
DROP_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "api-key",
        "host",
        "content-length",
        "transfer-encoding",
    }
)
#: Request extensions never forwarded to the fallback (they name the primary's connection).
DROP_EXTENSIONS: frozenset[str] = frozenset({"sni_hostname"})
#: Event: the consumer's `on_failover` raised; the failover went ahead uncounted.
FAILOVER_HOOK_FAILED = "failover_hook_failed"

_LOGGER = logging.getLogger("llm_ports.adapters.http.failover")
_ERR_CAP = 200


class FailoverState:
    """One turn's failover state, shared by every transport the turn builds.

    Attributes:
        failed_over: True once a request of this turn left the primary.
    """

    def __init__(self) -> None:
        """Start on the primary."""
        self.failed_over: bool = False


class FailoverTransport(httpx.AsyncBaseTransport):
    """An httpx transport over `wire` that fails over to a fallback base when the primary is unreachable.

    Args:
        wire: The transport every leg rides (primary and fallback alike).
        primary: The primary's base URL; requests are addressed under it.
        fallback: Returns the fallback's base URL, read per failover; empty = none configured.
        on_failover: REQUIRED. Called with the primary's error once per failover (the counter).
        state: The turn's state; None = a fresh one owned by this transport.
        rewrite_body: Edits a JSON-object body for the fallback; None sends the body unchanged.
        unreachable: The exception types that fail over.
        drop_headers: More header names never sent to the fallback, added to `DROP_HEADERS` (never
            replacing it: credentials and framing are always dropped).
    """

    def __init__(
        self,
        wire: httpx.AsyncBaseTransport,
        *,
        primary: str,
        fallback: Callable[[], str],
        on_failover: Callable[[BaseException], None],
        state: FailoverState | None = None,
        rewrite_body: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        unreachable: tuple[type[BaseException], ...] = UNREACHABLE,
        drop_headers: frozenset[str] = DROP_HEADERS,
    ) -> None:
        """Bind the wire, the two bases, the counter and the turn state."""
        if not callable(on_failover):
            raise TypeError("on_failover is required: an uncounted failover reads as health")
        self._wire = wire
        self._primary = primary.rstrip("/")
        self._prefix = httpx.URL(self._primary).raw_path.rstrip(b"/")
        self._fallback = fallback
        self._on_failover = on_failover
        self.state: FailoverState = state if state is not None else FailoverState()
        self._rewrite = rewrite_body
        self._unreachable = unreachable
        self._drop = DROP_HEADERS | {h.lower() for h in drop_headers}

    def _fallback_base(self) -> str:
        base = (self._fallback() or "").rstrip("/")
        return "" if base == self._primary else base

    def _suffix(self, raw: bytes) -> bytes:
        """`raw` (path + query) below the primary's own path prefix, cut only on a segment boundary."""
        p = self._prefix
        if p and (raw == p or raw[len(p) : len(p) + 1] in (b"/", b"?")) and raw.startswith(p):
            return raw[len(p) :]
        return raw

    def _redirect(self, request: httpx.Request, base: str, leg: str) -> httpx.Request:
        """The same request addressed under `base`, without credentials, marked with its leg."""
        suffix = self._suffix(request.url.raw_path)
        content = request.content
        if self._rewrite is not None:
            try:
                body = json.loads(content or b"null")
            except ValueError:
                body = None
            if isinstance(body, dict):
                content = json.dumps(self._rewrite(body)).encode()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in self._drop}
        return httpx.Request(
            request.method,
            base + suffix.decode("ascii"),
            headers=headers,
            content=content,
            extensions={
                **{k: v for k, v in request.extensions.items() if k not in DROP_EXTENSIONS},
                FAILOVER: leg,
            },
        )

    def _count(self, exc: BaseException) -> None:
        try:
            self._on_failover(exc)
        except Exception as hook_exc:
            _LOGGER.error(
                "%s %s",
                FAILOVER_HOOK_FAILED,
                {"error": f"{type(hook_exc).__name__}: {hook_exc}"[:_ERR_CAP], "cause": type(exc).__name__},
            )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Send to the primary, or to the fallback when this turn failed over or the primary is unreachable.

        Args:
            request: The request, addressed under `primary`.

        Returns:
            The response of whichever leg answered.

        Raises:
            httpx.HTTPError: Whatever the wire raises; an `unreachable` error only when there is no fallback.
        """
        await request.aread()
        if self.state.failed_over and (base := self._fallback_base()):
            return await self._wire.handle_async_request(self._redirect(request, base, STICKY))
        try:
            return await self._wire.handle_async_request(request)
        except self._unreachable as exc:
            base = self._fallback_base()
            if not base:
                raise
            self._count(exc)
            self.state.failed_over = True
            return await self._wire.handle_async_request(self._redirect(request, base, RESEND))

    async def aclose(self) -> None:
        """Close the wire."""
        await self._wire.aclose()


def leg(request: httpx.Request) -> str | None:
    """Which fallback leg `request` is (`RESEND`, `STICKY`), or None for a primary request.

    Args:
        request: A request a `FailoverTransport` passed down.

    Returns:
        The leg, or None. Never raises.
    """
    got = request.extensions.get(FAILOVER)
    return got if got in (RESEND, STICKY) else None


__all__ = [
    "DROP_EXTENSIONS",
    "DROP_HEADERS",
    "FAILOVER",
    "FAILOVER_HOOK_FAILED",
    "RESEND",
    "STICKY",
    "UNREACHABLE",
    "FailoverState",
    "FailoverTransport",
    "leg",
]
