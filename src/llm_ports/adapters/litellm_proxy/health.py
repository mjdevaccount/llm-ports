"""A LiteLLM proxy's health read from outside: there, serving every name sent, every route keyed.

Three reads fold into one status, and only `status` is the alerting signal:

    GET /health/liveliness (no auth)   non-200 or unreachable                  -> down
    GET /v1/models                     unreadable, or a required name absent   -> warn
    the route-auth probe (`routes`)    a route the consumer SENDS is keyless
                                       or rejected                             -> warn
    a recent fail-open past the proxy  (`recent_bypass`, inside the window)    -> warn
    the probe itself broke                                                     -> unknown

A dead route the consumer does not send is named in `reason` and `keyless_routes` while status
stays as it was: a permanent warn nobody can clear is one everyone learns to ignore. A route probe
that could not look stays out of `status` (its own `routes.status` says `unknown`), so a reader that
treats `unknown` as "the probe broke" never says that about a proxy that answered.

`required_models` is a callable because which names a consumer sends can depend on its own switches
(a cloud name counts only while its key is configured). A name missing from the proxy is a 400
"Invalid model name" on every call, invisible to liveliness alone.

Invariants:
    - `GatewayHealthProbe.read` never raises; `asyncio.CancelledError` propagates.
    - A transport error is `down`; any other exception is `unknown` (never a lying red).
    - A reason never carries an exception's message, only its type.
    - A reading is cached for `ttl_s`; the cache holds the folded status, the bypass rung included.

Rationale: ADR-0051.
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, Literal

from llm_ports._extras import extra
from llm_ports.adapters.litellm_proxy.routes import GatewayConfig, RouteAuth, RouteAuthProbe

with extra("http"):
    import httpx

#: The proxy's status: only this field is an alerting signal.
HealthStatus = Literal["ok", "warn", "down", "unknown"]
#: When the last fail-open past the proxy happened, and where; None when none is recorded.
RecentBypass = Callable[[], "tuple[dt.datetime, str] | None"]

LIVELINESS_PATH = "/health/liveliness"
MODELS_PATH = "/v1/models"


@dataclass(frozen=True, slots=True)
class GatewayHealth:
    """One health reading.

    Attributes:
        status: `ok`, `warn`, `down` or `unknown` (module table).
        reachable: Whether liveliness answered 200.
        url: The proxy base URL read.
        reason: Why the status is not ok, or a dead unsent route's name; None when there is nothing to say.
        missing_models: Required names the proxy does not serve, sorted; None when not read.
        routes: The route-auth roll-up; None when not probed.
        latency_ms: How long the read took.
    """

    status: HealthStatus
    reachable: bool
    url: str
    reason: str | None
    missing_models: tuple[str, ...] | None
    routes: RouteAuth | None
    latency_ms: int

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready dict; `keyless_routes` / `rejected_routes` are None when routes were not probed."""
        return {
            "status": self.status,
            "reachable": self.reachable,
            "url": self.url,
            "reason": self.reason,
            "missing_models": None if self.missing_models is None else list(self.missing_models),
            "keyless_routes": None if self.routes is None else list(self.routes.keyless),
            "rejected_routes": None if self.routes is None else list(self.routes.auth_failed),
            "routes": None if self.routes is None else self.routes.as_dict(),
            "latency_ms": self.latency_ms,
        }


def _join(reason: str | None, more: str) -> str:
    return f"{reason}; {more}" if reason else more


class GatewayHealthProbe:
    """Reads the proxy's health (module table); cached.

    Args:
        config: Where the proxy is.
        required_models: The model names the consumer sends now.
        routes: The route-auth probe to fold in; None skips it.
        recent_bypass: The last fail-open past the proxy; None when the consumer has none.
        bypass_window_s: How long a fail-open keeps an otherwise-ok status at `warn`.
        ttl_s: How long a reading is served from cache.
        transport: An httpx transport for every request.
        clock: A monotonic clock, injected for tests.
    """

    def __init__(
        self,
        config: GatewayConfig,
        *,
        required_models: Callable[[], Collection[str]],
        routes: RouteAuthProbe | None = None,
        recent_bypass: RecentBypass | None = None,
        bypass_window_s: float = 900.0,
        ttl_s: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config: GatewayConfig = config
        self._required, self._routes, self._bypass = required_models, routes, recent_bypass
        self._window = dt.timedelta(seconds=bypass_window_s)
        self._ttl_s, self._transport, self._clock = ttl_s, transport, clock
        self._val: GatewayHealth | None = None
        self._ts = 0.0

    def clear(self) -> None:
        """Drop the cached reading; the next read probes."""
        self._val = None

    async def read(self, *, timeout: float | None = None) -> GatewayHealth:
        """Return the proxy's health. Never raises.

        Args:
            timeout: The httpx timeout and the route probe's wait; `config.timeout_s` when None.
        """
        now = self._clock()
        if self._val is not None and now - self._ts < self._ttl_s:
            return self._val
        wait = self.config.timeout_s if timeout is None else timeout
        missing: tuple[str, ...] | None = None
        routes: RouteAuth | None = None
        reachable = False
        status: HealthStatus
        reason: str | None
        try:
            async with httpx.AsyncClient(timeout=wait, transport=self._transport) as c:
                r = await c.get(self.config.url(LIVELINESS_PATH))
                reachable = r.status_code == 200
                status, reason = ("ok", None) if reachable else ("down", f"HTTP {r.status_code}")
                if reachable:
                    missing, why = await self._missing(c)
                    if why:
                        status, reason = "warn", why
                    elif missing:
                        status, reason = "warn", f"gateway lacks model_name(s) we send: {', '.join(missing)}"
            if reachable and self._routes is not None:
                routes = await self._routes.read(timeout=wait)
                status, reason = self._fold_routes(routes, status, reason)
        except httpx.HTTPError as exc:
            reachable, status, reason = False, "down", f"unreachable: {type(exc).__name__}"
        except Exception as exc:  # the probe broke, not the proxy
            reachable, status, reason = False, "unknown", f"probe_error: {type(exc).__name__}"
        status, reason = self._fold_bypass(status, reason)
        val = GatewayHealth(
            status,
            reachable,
            self.config.base_url.rstrip("/"),
            reason,
            missing,
            routes,
            int((self._clock() - now) * 1000),
        )
        self._val, self._ts = val, now
        return val

    async def _missing(self, c: httpx.AsyncClient) -> tuple[tuple[str, ...] | None, str | None]:
        r = await c.get(self.config.url(MODELS_PATH), headers=self.config.headers())
        if r.status_code != 200:
            return None, f"models probe HTTP {r.status_code}"
        served = {m.get("id") for m in r.json().get("data", [])}
        return tuple(sorted(set(self._required()) - served)), None

    def _fold_routes(self, ra: RouteAuth, status: HealthStatus, reason: str | None) -> tuple[HealthStatus, str | None]:
        bad = ra.degraded_reason()
        if bad is None:
            return status, reason
        if ra.dead & set(self._required()):
            return "warn", _join(reason, bad)
        return status, _join(reason, f"configured but unsent (status unaffected): {bad}")

    def _fold_bypass(self, status: HealthStatus, reason: str | None) -> tuple[HealthStatus, str | None]:
        mark = self._bypass() if self._bypass is not None else None
        if status != "ok" or mark is None:
            return status, reason
        at, site = mark
        if dt.datetime.now(dt.UTC) - at < self._window:
            return "warn", f"traffic bypassed the gateway at {at.isoformat()} ({site})"
        return status, reason


__all__ = ["LIVELINESS_PATH", "MODELS_PATH", "GatewayHealth", "GatewayHealthProbe", "HealthStatus", "RecentBypass"]
