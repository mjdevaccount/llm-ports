"""The one Langfuse SDK 5 client per process, built so it neither drops nor double-counts spans.

Every module that talks to Langfuse through the SDK (the tracer, the prompt source, the feeds)
should build its client through `client()`. Three measured failure modes are why it is one factory
and not a constructor per caller (ADR-0054):

1. SDK 5 is OpenTelemetry-native. With no `tracer_provider` it attaches its span processor to the
   GLOBAL provider, and its default export filter exports every `gen_ai.*` span: a GenAI span the
   consumer's own tracing emits lands in Langfuse as a SECOND priced generation (measured: two
   generations and twice the cost per call), and Langfuse's spans leak into the consumer's trace
   backend. So the client gets a PRIVATE provider (a fresh `TracerProvider`, never set global) and
   exports Langfuse's own spans only (`is_langfuse_span`).
2. SDK 5's resource manager is a singleton PER PUBLIC KEY: whichever client is built first fixes
   the provider and the filter for every later one with that key, so a second constructor with SDK
   defaults silently undoes (1) depending on import order. Cache the result per key (the consumer
   holds the cache; `client()` itself builds a fresh client each call).
3. An SDK 5 client against a server older than `MIN_SERVER` drops every span inside its background
   exporter, and no warning reaches the caller. A server that REPORTS an older version is refused
   (None) with an event; a server whose version cannot be read builds anyway (a server down at boot
   must not cost tracing for the life of the process) and says so.

`mask` (the SDK's `MaskFunction`) is wrapped so it never raises: an exception there would cost the
span, so a failing mask passes the data through and emits `MASK_FAILED`.

`ServerVersion` is the async, cached read of the same health route for routing reads by server
major (Metrics v2 and Observations v2 exist only on v4): a failed probe is never cached as unknown,
it falls back to the last known major for a short while.

Rationale: ADR-0054.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from pydantic import SecretStr

from llm_ports._extras import extra
from llm_ports.observability._events import EventHook, guarded_events

with extra("langfuse"):
    import httpx  # httpx and the OTel SDK are the langfuse SDK's own dependencies
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span
    from opentelemetry.sdk.trace import TracerProvider

#: The oldest server an SDK 5 client exports to (an older one drops every span silently).
MIN_SERVER: tuple[int, int] = (4, 59)
#: The unauthenticated route that answers `{"version": "..."}`.
HEALTH_PATH = "/api/public/health"

#: Event: the server reported a version older than `min_server`; no client was built.
SERVER_TOO_OLD = "langfuse_server_too_old"
#: Event: the server's version could not be read; the client was built anyway.
VERSION_UNREAD = "langfuse_version_unread"
#: Event: the consumer's mask raised; the data passed through unmasked.
MASK_FAILED = "langfuse_mask_failed"
#: Event: a `ServerVersion` probe failed (carries the last known major, or None).
VERSION_PROBE_FAILED = "langfuse_version_probe_failed"

_LOGGER = "llm_ports.adapters.langfuse.client"
_ERR_CAP = 200

#: The SDK's mask signature: `mask(data=...) -> masked data`.
Mask = Callable[..., Any]


def parse_version(raw: object) -> tuple[int, int] | None:
    """`(major, minor)` from a health answer's `version` (`"v4.63.1"`, `"4.59"`); None when unparseable.

    Args:
        raw: The `version` value.

    Returns:
        The pair, or None. Never raises.
    """
    try:
        parts = str(raw).strip().lstrip("v").split(".")
        return int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return None


def server_version(
    base_url: str, *, timeout_s: float = 3.0, transport: httpx.BaseTransport | None = None
) -> tuple[int, int] | None:
    """The server's `(major, minor)` from its unauthenticated health route, synchronously.

    Args:
        base_url: The server's base URL.
        timeout_s: The request's timeout.
        transport: The httpx transport (a `MockTransport` in tests); None = the default.

    Returns:
        The version, or None when it cannot be read (unreachable, non-2xx, unparseable). Never raises.
    """
    try:
        with httpx.Client(timeout=timeout_s, transport=transport) as c:
            r = c.get(f"{base_url.rstrip('/')}{HEALTH_PATH}")
            r.raise_for_status()
            return parse_version(r.json()["version"])
    except Exception:
        return None


def guarded_mask(mask: Mask, on_event: EventHook | None = None) -> Mask:
    """Wrap a mask so it never raises: on an exception the data passes through and `MASK_FAILED` fires.

    Args:
        mask: The consumer's mask (`mask(data=...)`).
        on_event: Receives `MASK_FAILED`; None logs it to `llm_ports.adapters.langfuse.client`.

    Returns:
        The guarded mask.
    """
    emit = guarded_events(on_event, _LOGGER)

    def masked(*, data: Any, **kw: Any) -> Any:
        try:
            return mask(data=data, **kw)
        except Exception as exc:
            emit(logging.ERROR, MASK_FAILED, {"error": type(exc).__name__})
            return data

    return masked


def client(
    public_key: str,
    secret_key: SecretStr,
    base_url: str,
    *,
    mask: Mask | None = None,
    min_server: tuple[int, int] = MIN_SERVER,
    version: Callable[[str], tuple[int, int] | None] = server_version,
    on_event: EventHook | None = None,
    **options: Any,
) -> Langfuse | None:
    """Probe the server once, then build an SDK 5 client on a private provider exporting only its own spans.

    Args:
        public_key: The project's public key.
        secret_key: The project's secret key.
        base_url: The server's base URL.
        mask: The consumer's mask, wrapped by `guarded_mask`; None = no masking.
        min_server: The oldest server version to build for.
        version: Reads the server version from `base_url` (`server_version`; injected in tests).
        on_event: Receives `SERVER_TOO_OLD`, `VERSION_UNREAD`, `MASK_FAILED`; None logs them to
            `llm_ports.adapters.langfuse.client`.
        **options: Passed to `Langfuse(...)` (they may not override the provider or the filter).

    Returns:
        The client; None when the server reports a version older than `min_server`. Never raises
        on the probe (construction errors from the SDK propagate).

    Invariants:
        - `tracer_provider` is a fresh provider, never the global one.
        - `should_export_span` is `is_langfuse_span`.
    """
    emit = guarded_events(on_event, _LOGGER)
    for key in ("tracer_provider", "should_export_span"):
        if key in options:
            raise TypeError(f"client() owns {key!r}; it cannot be overridden")
    ver = version(base_url)
    if ver is not None and ver < min_server:
        emit(
            logging.ERROR,
            SERVER_TOO_OLD,
            {"server": ".".join(map(str, ver)), "need": ".".join(map(str, min_server))},
        )
        return None
    if ver is None:
        emit(logging.WARNING, VERSION_UNREAD, {"base_url": base_url})
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key.get_secret_value(),
        base_url=base_url,
        tracer_provider=TracerProvider(),
        should_export_span=is_langfuse_span,
        mask=None if mask is None else guarded_mask(mask, on_event),
        **options,
    )


class ServerVersion:
    """The server's major version, read async from its health route and cached.

    A good read is held `ttl_s`. A failed read is never cached as unknown: it answers the last
    known major (the version moves only at a deliberate upgrade, and an unknown answer may refuse
    work), held `fallback_ttl_s` so the probe retries soon (it fails most at an upgrade restart).
    With no last known major a failed read is None.

    Attributes:
        base_url: The server's base URL.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 10.0,
        ttl_s: float = 600.0,
        fallback_ttl_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_event: EventHook | None = None,
    ) -> None:
        """Bind the server and the cache policy.

        Args:
            base_url: The server's base URL.
            timeout_s: The probe's timeout.
            ttl_s: How long a good read is held.
            fallback_ttl_s: How long a last-known fallback is held after a failed read.
            transport: The httpx transport (a `MockTransport` in tests); None = the default.
            clock: Monotonic seconds (injected in tests).
            on_event: Receives `VERSION_PROBE_FAILED`; None logs it to `llm_ports.adapters.langfuse.client`.
        """
        self.base_url: str = base_url.rstrip("/")
        self._timeout = timeout_s
        self._ttl = ttl_s
        self._fallback_ttl = fallback_ttl_s
        self._transport = transport
        self._clock = clock
        self._emit = guarded_events(on_event, _LOGGER)
        self._held: tuple[int, float] | None = None  # (major, expires at)
        self._last: int | None = None

    def clear(self) -> None:
        """Forget the cache and the last known major."""
        self._held, self._last = None, None

    async def major(self) -> int | None:
        """The server's major version (cached), the last known one after a failed read, or None.

        Returns:
            The major, or None when no read has ever succeeded and this one failed. Never raises
            (cancellation propagates).
        """
        now = self._clock()
        if self._held is not None and now < self._held[1]:
            return self._held[0]
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as c:
                r = await c.get(f"{self.base_url}{HEALTH_PATH}")
                r.raise_for_status()
                ver = parse_version(r.json()["version"])
                if ver is None:
                    raise ValueError("unparseable version")
        except Exception as exc:
            self._emit(
                logging.WARNING,
                VERSION_PROBE_FAILED,
                {"error": f"{type(exc).__name__}: {exc}"[:_ERR_CAP], "last_known": self._last},
            )
            self._held = None if self._last is None else (self._last, now + self._fallback_ttl)
            return self._last
        self._last = ver[0]
        self._held = (ver[0], now + self._ttl)
        return ver[0]


__all__ = [
    "HEALTH_PATH",
    "MASK_FAILED",
    "MIN_SERVER",
    "SERVER_TOO_OLD",
    "VERSION_PROBE_FAILED",
    "VERSION_UNREAD",
    "Mask",
    "ServerVersion",
    "client",
    "guarded_mask",
    "parse_version",
    "server_version",
]
