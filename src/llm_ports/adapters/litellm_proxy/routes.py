"""Whether each vendor route behind a LiteLLM proxy can authenticate, probed without spending a token.

A proxy's `GET /v1/models` lists every configured model name whether or not its key resolved, and
`GET /v1/model/info` strips `api_key` from every deployment, so key presence is not readable from
outside. The probe asks instead: `POST /utils/token_counter?call_endpoint=true` with a route's model
name makes the proxy resolve the deployment and call the vendor's own token-count endpoint with that
deployment's key (free, rate-limited, never billed). The answer says who counted:

    the vendor, with the route's key          -> 200, `tokenizer_type` in VENDOR_COUNTERS  -> ok
                                                 (Gemini: empty type, `original_response.totalTokens`)
    the vendor refused the key                -> 401 / 403, or a 200 carrying that status   -> auth_failed
    no key resolved                           -> 200 from a LOCAL_FALLBACKS tokenizer, or the
                                                 proxy's own 401 "No <vendor> API key is set"  -> keyless
    anything else, an unmeasured shape too    -> unknown

Only chat-mode routes with no `api_base` are probed by default (`vendor_chat_routes`): a route to
a self-hosted server carries a placeholder key by design, and an embedding route's counter answers
None, which would read as keyless. Both the route selector and the judge are injected, so a consumer
with another proxy version passes its own.

Invariants:
    - `RouteAuthProbe.read` never raises; `asyncio.CancelledError` propagates.
    - Zero routes probed is `unknown`, never `ok`: nothing looked at is not everything passed.
    - An unmeasured answer is `unknown`, never `keyless`: `keyless` demotes a route and can page.
    - A reason never carries an exception's message, only its type (a send-side error can quote the
      bearer header).
    - One probe runs at a time per event loop (single-flight), on its own budget: a caller with a
      shorter wait gets an uncached `unknown` while the probe finishes and fills the cache.

Rationale: ADR-0051.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, SecretStr

from llm_ports._extras import extra

with extra("http"):
    import httpx

#: One route's verdict.
RouteVerdict = Literal["ok", "keyless", "auth_failed", "unknown"]
#: The roll-up over every route: `warn` when a route is keyless or rejected.
RouteStatus = Literal["ok", "warn", "unknown"]
#: A judge: one token-counter answer (status code, parsed JSON body or None) to (verdict, detail).
Judge = Callable[[int, Any], "tuple[RouteVerdict, str]"]
#: A route selector: the `/v1/model/info` `data` list to the model names worth probing.
RouteSelector = Callable[[Sequence[Mapping[str, Any]]], list[str]]

INFO_PATH = "/v1/model/info"
COUNT_PATH = "/utils/token_counter"
#: `tokenizer_type` when the vendor counted with the route's key.
VENDOR_COUNTERS = frozenset({"anthropic_api", "openai_api"})
#: `tokenizer_type` when the proxy fell back to a local tokenizer because no key resolved.
LOCAL_FALLBACKS = frozenset({"huggingface_tokenizer", "openai_tokenizer"})
#: The proxy's own no-key refusal; matched on the message, because its 401 is the code a vendor
#: rejection carries too. The vendor slot is a bounded run of name words ("Azure OpenAI").
NO_KEY_MESSAGE = re.compile(r"\bNo [\w .-]{1,40}? API key is set for model\b")
#: The probe body: OpenAI-style counters read `messages`, Gemini's reads only `contents`.
_PROBE_MESSAGES = [{"role": "user", "content": "ping"}]
_PROBE_CONTENTS = [{"role": "user", "parts": [{"text": "ping"}]}]


class GatewayConfig(BaseModel):
    """Where the proxy is and how to authenticate to it; the consumer builds it from its own config.

    Attributes:
        base_url: The proxy's base URL; a trailing slash is ignored.
        api_key: The proxy key, sent as a bearer token; None or empty sends none.
        timeout_s: The default per-read wait, in seconds.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    base_url: str
    api_key: SecretStr | None = None
    timeout_s: float = 2.5

    def url(self, path: str) -> str:
        """Return `path` under the base URL. Pure."""
        return self.base_url.rstrip("/") + path

    def headers(self) -> dict[str, str]:
        """Return the request headers, the bearer token included when a key is set. Pure."""
        h = {"Content-Type": "application/json"}
        key = self.api_key.get_secret_value() if self.api_key is not None else ""
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h


@dataclass(frozen=True, slots=True)
class RouteResult:
    """One route's verdict and the sentence that explains it."""

    verdict: RouteVerdict
    detail: str


@dataclass(frozen=True, slots=True)
class RouteAuth:
    """Every probed route's verdict and the roll-up.

    Attributes:
        status: `ok`, `warn` (a route is keyless or rejected), or `unknown` (the model list or a
            route could not be probed, or nothing was probed).
        reason: Why the probe could not look; None when it did.
        routes: model name -> its result.
        keyless: Routes no key reached the vendor for, sorted.
        auth_failed: Routes whose key the vendor rejects, sorted.
        unknown: Routes the probe could not judge, sorted.
        probed_at: When the roll-up was made (aware).
    """

    status: RouteStatus
    reason: str | None
    routes: Mapping[str, RouteResult] = field(default_factory=dict)
    keyless: tuple[str, ...] = ()
    auth_failed: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    probed_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.UTC))

    @property
    def dead(self) -> frozenset[str]:
        """Routes that cannot authenticate: keyless or rejected."""
        return frozenset(self.keyless) | frozenset(self.auth_failed)

    def degraded_reason(self) -> str | None:
        """The sentence naming every route that cannot authenticate, or None when none."""
        parts = []
        if self.keyless:
            parts.append(f"gateway route(s) with NO key: {', '.join(self.keyless)}")
        if self.auth_failed:
            parts.append(f"gateway route(s) whose key the vendor REJECTS: {', '.join(self.auth_failed)}")
        return "; ".join(parts) or None

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready dict: lists for the name tuples, an ISO time, `{verdict, detail}` per route."""
        return {
            "status": self.status,
            "reason": self.reason,
            "routes": {n: {"verdict": r.verdict, "detail": r.detail} for n, r in self.routes.items()},
            "keyless": list(self.keyless),
            "auth_failed": list(self.auth_failed),
            "unknown": list(self.unknown),
            "probed_at": self.probed_at.isoformat(),
        }


def vendor_chat_routes(info: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the chat-mode model names with no `api_base` (the routes that reach a vendor), sorted. Pure."""
    out: set[str] = set()
    for m in info:
        params = m.get("litellm_params") or {}
        mode = (m.get("model_info") or {}).get("mode") or "chat"
        name = m.get("model_name")
        if name and not params.get("api_base") and mode == "chat":
            out.add(str(name))
    return sorted(out)


def judge_count(status_code: int, body: Any) -> tuple[RouteVerdict, str]:
    """Judge one token-counter answer. Pure; never raises.

    Args:
        status_code: The proxy's HTTP status.
        body: The parsed JSON body, or None when it was not JSON.

    Returns:
        (verdict, detail), per the module table.
    """
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict) and NO_KEY_MESSAGE.search(str(err.get("message") or "")):
        return "keyless", f"no key reached the vendor: the gateway refused to count (HTTP {status_code}, no key set)"
    is_body = status_code == 200 and isinstance(body, dict)
    code = body.get("status_code") if is_body and body.get("error") else status_code
    if code in (401, 403):
        return "auth_failed", f"vendor rejected the route's key (HTTP {code})"
    if not is_body or body.get("error"):
        return "unknown", f"token_counter / vendor counter HTTP {code}"
    tok = str(body.get("tokenizer_type") or "")
    if tok in VENDOR_COUNTERS:
        return "ok", f"vendor counted with the route's key ({tok})"
    vendor = body.get("original_response")
    if not tok and isinstance(vendor, dict) and isinstance(vendor.get("totalTokens"), int):
        return "ok", "vendor counted with the route's key (gemini countTokens)"
    if tok in LOCAL_FALLBACKS:
        return "keyless", f"no key reached the vendor: LiteLLM fell back to {tok}"
    return "unknown", f"unrecognised token_counter shape (tokenizer_type={tok or 'absent'})"


def summarise_routes(
    routes: Mapping[str, RouteResult], reason: str | None, *, now: dt.datetime | None = None
) -> RouteAuth:
    """Roll per-route results up. Pure; never raises.

    A degraded route outranks an unprobed one, and zero routes with no reason is `unknown` with a
    reason saying nothing was probed.
    """
    keyless = tuple(sorted(n for n, r in routes.items() if r.verdict == "keyless"))
    rejected = tuple(sorted(n for n, r in routes.items() if r.verdict == "auth_failed"))
    unknown = tuple(sorted(n for n, r in routes.items() if r.verdict == "unknown"))
    if not routes and reason is None:
        reason = "no vendor chat route found in /v1/model/info: nothing was probed"
    status: RouteStatus
    if keyless or rejected:
        status = "warn"
    elif reason is not None or unknown:
        status = "unknown"
    else:
        status = "ok"
    return RouteAuth(status, reason, dict(routes), keyless, rejected, unknown, now or dt.datetime.now(dt.UTC))


class RouteAuthProbe:
    """Probes every selected route's key through the proxy's token counter; cached, single-flight.

    Args:
        config: Where the proxy is.
        select: Which routes to probe, from `/v1/model/info`; `vendor_chat_routes` by default.
        judge: How to read one counter answer; `judge_count` by default.
        budget_s: The probe's own bound over the whole batch (model info and every counter call).
        ttl_s: How long an all-`ok` roll-up is served from cache.
        ttl_short_s: How long any other roll-up is, so a fixed key clears soon.
        transport: An httpx transport for every request (a counted one, or a test's `MockTransport`).
        clock: A monotonic clock, injected for tests.
    """

    def __init__(
        self,
        config: GatewayConfig,
        *,
        select: RouteSelector = vendor_chat_routes,
        judge: Judge = judge_count,
        budget_s: float = 8.0,
        ttl_s: float = 600.0,
        ttl_short_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config: GatewayConfig = config
        self._select, self._judge, self._transport, self._clock = select, judge, transport, clock
        self._budget_s, self._ttl_s, self._ttl_short_s = budget_s, ttl_s, ttl_short_s
        self._val: RouteAuth | None = None
        self._ts = 0.0
        self._ttl = ttl_s
        self._task: asyncio.Task[RouteAuth] | None = None

    def clear(self) -> None:
        """Drop the cached roll-up; the next read probes."""
        self._val = None

    def cached(self) -> RouteAuth | None:
        """The roll-up while it is fresh, else None. Never probes."""
        if self._val is not None and self._clock() - self._ts < self._ttl:
            return self._val
        return None

    async def read(self, *, timeout: float | None = None) -> RouteAuth:
        """Return every route's verdict. Never raises.

        Args:
            timeout: How long this caller waits; None waits for the probe, which its own budget
                bounds. Past `timeout` the caller gets an uncached `unknown` and the probe keeps
                running into the cache.
        """
        if (hit := self.cached()) is not None:
            return hit
        if timeout is None:  # the probe bounds itself by `budget_s`
            return await asyncio.shield(self._inflight())
        try:
            return await asyncio.wait_for(asyncio.shield(self._inflight()), timeout)
        except TimeoutError:
            return summarise_routes({}, f"route probe still running past this caller's {timeout:g}s wait (not cached)")

    async def verdict(self, model_name: str, *, timeout: float = 4.0) -> RouteVerdict | None:
        """One route's verdict, or None when it is not a probed route. Never raises."""
        r = (await self.read(timeout=timeout)).routes.get(model_name)
        return r.verdict if r else None

    def _inflight(self) -> asyncio.Task[RouteAuth]:
        loop = asyncio.get_running_loop()
        t = self._task
        if t is None or t.done() or t.get_loop() is not loop:
            t = loop.create_task(self._probe_all())
            self._task = t
        return t

    async def _probe_one(self, c: httpx.AsyncClient, name: str) -> tuple[str, RouteResult]:
        try:
            r = await c.post(
                self.config.url(COUNT_PATH),
                params={"call_endpoint": "true"},
                headers=self.config.headers(),
                json={"model": name, "messages": _PROBE_MESSAGES, "contents": _PROBE_CONTENTS},
            )
            try:
                body: Any = r.json()
            except ValueError:
                body = None
            verdict, detail = self._judge(r.status_code, body)
        except httpx.HTTPError as exc:
            verdict, detail = "unknown", f"probe failed: {type(exc).__name__}"
        return name, RouteResult(verdict, detail)

    async def _probe_all(self) -> RouteAuth:
        """The only cache writer; bounded by `budget_s` as a whole."""
        started = self._clock()
        try:
            async with (
                asyncio.timeout(self._budget_s),
                httpx.AsyncClient(timeout=self._budget_s, transport=self._transport) as c,
            ):
                r = await c.get(self.config.url(INFO_PATH), headers=self.config.headers())
                if r.status_code != 200:
                    val = summarise_routes({}, f"model info HTTP {r.status_code}")
                else:
                    names = self._select(r.json().get("data") or [])
                    got = await asyncio.gather(*(self._probe_one(c, n) for n in names))
                    val = summarise_routes(dict(got), None)
        except Exception as exc:  # the probe broke, not a route
            val = summarise_routes({}, f"probe_error: {type(exc).__name__}")
        self._val, self._ts = val, started
        self._ttl = self._ttl_s if val.status == "ok" else self._ttl_short_s
        return val


__all__ = [
    "COUNT_PATH",
    "INFO_PATH",
    "LOCAL_FALLBACKS",
    "NO_KEY_MESSAGE",
    "VENDOR_COUNTERS",
    "GatewayConfig",
    "Judge",
    "RouteAuth",
    "RouteAuthProbe",
    "RouteResult",
    "RouteSelector",
    "RouteStatus",
    "RouteVerdict",
    "judge_count",
    "summarise_routes",
    "vendor_chat_routes",
]
