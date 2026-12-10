"""The httpx2 wire under the adapter's OpenAI-compatible clients.

pydantic-ai and the OpenAI SDK speak httpx2, and a legacy `httpx.AsyncClient` handed to an
OpenAI-compatible provider is deprecated there. `openai_compatible` and
`openai_compatible_embeddings` therefore always build an `httpx2.AsyncClient`, and still accept a
caller's transport from either library: `as_httpx2` passes an httpx2 transport through and carries
a legacy httpx one across `LegacyTransport`.

Invariants:
    - A legacy transport sees every request in full (method, URL, headers, body, extensions) and
      its reply reaches the client with status, headers and the decoded body.
    - A 2xx `text/event-stream` reply crosses chunk by chunk, as the legacy transport yields it:
      the client sees the first event before the last byte is sent, and closing the httpx2
      response closes the legacy one. Any other reply is read whole before it is returned.
    - A legacy `httpx.TransportError` re-raises as the httpx2 error of the same name
      (`httpx2.TransportError` when httpx2 has none), chained from the original, so the SDK's
      connection and timeout handling sees its own types. Any other exception passes through
      unchanged, so a caller's gate refusal still classifies as `gated`.

Rationale: ADR-0009, ADR-0067.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from llm_ports._extras import extra

with extra("pydantic-ai"):
    import httpx
    import httpx2

    from llm_ports.adapters._index_order import HOP_HEADERS, ordered_reply


def as_httpx2(
    transport: httpx2.AsyncBaseTransport | httpx.AsyncBaseTransport | None,
) -> httpx2.AsyncBaseTransport | None:
    """Return `transport` as one an `httpx2.AsyncClient` can use; None stays None (httpx2's own)."""
    if transport is None or isinstance(transport, httpx2.AsyncBaseTransport):
        return transport
    return LegacyTransport(transport)


def _as_httpx2_error(exc: httpx.TransportError, request: httpx2.Request) -> httpx2.TransportError:
    cls = getattr(httpx2, type(exc).__name__, None)
    if not (isinstance(cls, type) and issubclass(cls, httpx2.TransportError)):
        cls = httpx2.TransportError
    return cls(str(exc), request=request)


def _is_event_stream(resp: httpx.Response) -> bool:
    kind: str = resp.headers.get("content-type", "")
    return kind.split(";")[0].strip().lower() == "text/event-stream"


class _Relayed(httpx2.AsyncByteStream):
    """A legacy response's decoded body, passed on chunk by chunk; closing it closes the legacy response."""

    def __init__(self, resp: httpx.Response, request: httpx2.Request) -> None:
        self._resp = resp
        self._request = request

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._resp.aiter_bytes():
                yield chunk
        except httpx.TransportError as exc:
            raise _as_httpx2_error(exc, self._request) from exc

    async def aclose(self) -> None:
        await self._resp.aclose()


class LegacyTransport(httpx2.AsyncBaseTransport):
    """An httpx2 transport that sends each request through a legacy httpx transport.

    Args:
        inner: The legacy transport that sends the request.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send `request` through the legacy transport and return its reply as an httpx2 response."""
        legacy = httpx.Request(
            request.method,
            str(request.url),
            headers=request.headers.raw,
            content=await request.aread(),
            extensions=request.extensions,
        )
        try:
            resp = await self._inner.handle_async_request(legacy)
            headers = [(k, v) for k, v in resp.headers.multi_items() if k.lower() not in HOP_HEADERS]
            if resp.status_code < 400 and _is_event_stream(resp):
                return httpx2.Response(
                    resp.status_code, headers=headers, stream=_Relayed(resp, request), request=request
                )
            try:
                content = await resp.aread()
            finally:
                await resp.aclose()
        except httpx.TransportError as exc:
            raise _as_httpx2_error(exc, request) from exc
        return httpx2.Response(resp.status_code, headers=headers, content=content, request=request)

    async def aclose(self) -> None:
        """Close the legacy transport."""
        await self._inner.aclose()


class IndexOrdered(httpx2.AsyncBaseTransport):
    """`IndexOrderedTransport` for an httpx2 client: a 200 reply's index-keyed list, re-sorted by `index`.

    Args:
        inner: The transport that sends the request; None uses httpx2's own.

    Invariants:
        - A non-200 reply, a path not in `INDEXED_LISTS`, an unreadable body, or a list already in
          index order is returned unchanged.
    """

    def __init__(self, inner: httpx2.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx2.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send `request` through the inner transport and return the reply with its list in index order."""
        resp = await self._inner.handle_async_request(request)
        return await ordered_reply(
            resp,
            request.url.path,
            lambda headers, body: httpx2.Response(200, headers=headers, json=body, request=request),
        )

    async def aclose(self) -> None:
        """Close the inner transport."""
        await self._inner.aclose()


__all__: list[str] = []
