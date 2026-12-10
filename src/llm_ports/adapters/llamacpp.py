"""What a llama.cpp server says about itself: whether it is ready, what it was launched with, a token count.

`llama-server` answers three things no OpenAI-wire endpoint does:

- `GET /health`: 200 `{"status": "ok"}` when the model is loaded, 503 with
  `{"error": {"message": "Loading model", ...}}` while it loads.
- `GET /props`: the context size the server was launched with
  (`default_generation_settings.n_ctx`) and its slot count (`total_slots`).
- `POST /apply-template` then `POST /tokenize`: the prompt its chat template builds from a message
  list, and that prompt's tokens.

`LlamaCppProbe` is a `Probe` over the first, `read_props` reads the second, and
`LlamaCppTokenCounter` is a `TokenCounter` over the third, so a self-hosted role can run
`context="check"` against the server's own tokenizer and a consumer can compare its table's
`context_window` with the window the server really has.

`base_url` is the server's root, with no `/v1`. Behind a model-swapping proxy it is the proxy's
pass-through to one model's server; a request there may make the proxy load that model, so probe a
swapped model only when loading it is acceptable.

Invariants:
    - Nothing here raises for a server fault; `asyncio.CancelledError` propagates.
    - `LlamaCppProbe.probe`: `up` on a 200; `unknown` with reason `loading` on the server's own
      "Loading model" 503 (a breaker opens on `down` only, and a loading server is not dead);
      otherwise the same states as `HttpProbe`. `Health.models` is always None: `/health` lists none.
    - `read_props` returns None when the server could not be read; a field the reply lacks is None,
      never a default.
    - `LlamaCppTokenCounter.count` is the server's tokenizer over the server's own template, method
      `tokenizer`: what the server will read, to within a begin-of-sequence token it may add itself. A request with tools is `unsupported`: `/apply-template` renders messages only,
      and a count without the tool definitions would be an undercount presented as exact.
    - `Health.reason` and a count failure's reason name an exception by its type only.

Rationale: ADR-0069.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any

from llm_ports._extras import extra
from llm_ports._headers import header_value_ok
from llm_ports.adapters._classify import WireFacts, classify_core, kind_for_status
from llm_ports.adapters._token_count import COUNT_TIMEOUT_S, UNSUPPORTED_STATUS, count_payload
from llm_ports.ports import Counted, Health, Message, Tool, failure
from llm_ports.ports.outcomes import REASON_MAX

with extra("http"):
    import httpx

#: The probe's and the props read's deadline when the caller names none, in seconds.
DEADLINE_S = 5.0
#: The reason a probe gives for a server that answered its own "Loading model" 503.
LOADING = "loading"
_AUTH = frozenset({401, 403})
_UNSENT: tuple[type[Exception], ...] = (httpx.LocalProtocolError, httpx.UnsupportedProtocol)


@dataclass(frozen=True, slots=True)
class ServerProps:
    """What one llama.cpp server was launched with.

    Attributes:
        n_ctx: The context size of one slot, in tokens; None when the reply did not carry it.
        total_slots: How many requests the server runs at once; None when not carried.
        model_path: The model file the server loaded; None when not carried.
    """

    n_ctx: int | None = None
    total_slots: int | None = None
    model_path: str | None = None


def _root(base_url: str) -> str:
    if not base_url:
        raise ValueError("llamacpp: base_url is required")
    return base_url.rstrip("/")


def _headers(secret: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret}"} if secret else {}


def _is_loading(resp: httpx.Response) -> bool:
    """True for the server's own loading reply: a 503 whose error message says so."""
    if resp.status_code != 503:
        return False
    try:
        body = resp.json()
    except ValueError:
        return False
    err = body.get("error") if isinstance(body, dict) else None
    message = err.get("message") if isinstance(err, dict) else None
    return isinstance(message, str) and "loading model" in message.lower()


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def props_from(body: Any) -> ServerProps:
    """Read a `/props` reply. Pure; a field that is absent or of the wrong type is None."""
    if not isinstance(body, dict):
        return ServerProps()
    settings = body.get("default_generation_settings")
    path = body.get("model_path")
    return ServerProps(
        n_ctx=_int(settings.get("n_ctx")) if isinstance(settings, dict) else None,
        total_slots=_int(body.get("total_slots")),
        model_path=path if isinstance(path, str) and path else None,
    )


class LlamaCppProbe:
    """A `Probe` over one llama.cpp server's `/health`.

    Args:
        base_url: The server's root, e.g. `http://localhost:8080`.
        secret: Sent as a bearer token; None sends no `Authorization` header.
        deadline_s: The whole probe's deadline, connection included.
        transport: Replaces httpx's own transport (a test's `MockTransport`).
        clock: Monotonic seconds; injectable for tests.

    Raises:
        ValueError: At construction, when `base_url` is empty.
    """

    __slots__ = ("_clock", "_deadline_s", "_secret", "_transport", "url")

    def __init__(
        self,
        base_url: str,
        *,
        secret: str | None = None,
        deadline_s: float = DEADLINE_S,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.url: str = f"{_root(base_url)}/health"
        self._secret = secret
        self._deadline_s = deadline_s
        self._transport = transport
        self._clock = clock

    def __repr__(self) -> str:
        return f"LlamaCppProbe({self.url!r})"  # never the secret

    async def probe(self) -> Health:
        """Ask `/health` once. Never raises; the module invariants state the outcomes."""
        if self._secret is not None and not header_value_ok(self._secret):
            return Health("unknown", reason="probe failed: the secret is not a valid header value")
        start = self._clock()
        try:
            try:
                async with (
                    asyncio.timeout(self._deadline_s),
                    httpx.AsyncClient(timeout=self._deadline_s, transport=self._transport) as client,
                ):
                    resp = await client.get(self.url, headers=_headers(self._secret))
            except _UNSENT as exc:
                return Health("unknown", reason=f"probe failed: {type(exc).__name__}")
            except (httpx.TransportError, TimeoutError) as exc:
                return Health("down", reason=type(exc).__name__)
            latency = self._clock() - start
            status = resp.status_code
            if _is_loading(resp):
                return Health("unknown", reason=LOADING, latency_s=latency)
            if status in _AUTH:
                return Health("unknown", reason=f"auth: HTTP {status}", latency_s=latency)
            if status in UNSUPPORTED_STATUS:
                return Health("unknown", reason=f"HTTP {status}: no /health here", latency_s=latency)
            if status >= 400:
                return Health("down", reason=f"HTTP {status}", latency_s=latency)
            return Health("up", latency_s=latency)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # the probe broke: say so, never claim the server is down
            return Health("unknown", reason=f"probe failed: {type(exc).__name__}"[:REASON_MAX])


async def read_props(
    base_url: str,
    *,
    secret: str | None = None,
    deadline_s: float = DEADLINE_S,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ServerProps | None:
    """Read what the server at `base_url` was launched with (`GET /props`).

    Returns:
        The server's props, or None when it could not be reached, answered with an error status
        (a loading server included), or sent a body that is not JSON. Never raises.

    Raises:
        ValueError: `base_url` is empty.
    """
    url = f"{_root(base_url)}/props"
    try:
        async with (
            asyncio.timeout(deadline_s),
            httpx.AsyncClient(timeout=deadline_s, transport=transport) as client,
        ):
            resp = await client.get(url, headers=_headers(secret))
        if resp.status_code >= 300:
            return None
        return props_from(resp.json())
    except asyncio.CancelledError:
        raise
    except Exception:  # a read that failed has nothing to say; the caller keeps its table's value
        return None


class LlamaCppTokenCounter:
    """A `TokenCounter` over one llama.cpp server's own template and tokenizer.

    Args:
        base_url: The server's root, e.g. `http://localhost:8080`.
        models: The model ids this server counts; others are `unsupported` with no request. None
            counts every model (one server serves one model, whatever id the request names).
        secret: Sent as a bearer token when set.
        timeout_s: The timeout of each of the two requests, in seconds.
        transport: Replaces httpx's own transport (a test's `MockTransport`).

    Raises:
        ValueError: At construction, when `base_url` is empty.
    """

    def __init__(
        self,
        base_url: str,
        *,
        models: Collection[str] | None = None,
        secret: str | None = None,
        timeout_s: float = COUNT_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._root = _root(base_url)
        self._models = frozenset(models) if models is not None else None
        self._headers = _headers(secret)
        self._timeout_s = timeout_s
        self._transport = transport

    def __repr__(self) -> str:
        return f"LlamaCppTokenCounter({self._root!r})"  # never the secret

    async def count(
        self, model: str, *, system: str, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> Counted:
        """Count what the server's template and tokenizer make of this request; never raises."""
        if tools or (self._models is not None and model not in self._models):
            return Counted(None, "unsupported")
        body = {"messages": count_payload(model, system, messages, ())["messages"]}
        try:
            async with httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport) as client:
                templated = await client.post(f"{self._root}/apply-template", json=body, headers=self._headers)
                early = _refused(templated)
                if early is not None:
                    return early
                prompt = _field(templated, "prompt", str)
                if prompt is None:
                    return _unreadable("apply-template reply has no string 'prompt'")
                tokens = await client.post(
                    f"{self._root}/tokenize",
                    json={"content": prompt, "add_special": False, "parse_special": True},
                    headers=self._headers,
                )
        except httpx.HTTPError as exc:
            got = classify_core(exc, WireFacts())
            assert got is not None  # an exception always classifies
            why = f"count transport: {type(exc).__name__}"
            return Counted(None, "tokenizer", failure=replace(got, reason=why[:REASON_MAX]))
        early = _refused(tokens)
        if early is not None:
            return early
        listed = _field(tokens, "tokens", list)
        if listed is None:
            return _unreadable("tokenize reply has no 'tokens' list")
        return Counted(len(listed), "tokenizer")


def _refused(r: httpx.Response) -> Counted | None:
    """The count a non-2xx reply ends with; None for a 2xx."""
    if r.status_code in UNSUPPORTED_STATUS:
        return Counted(None, "unsupported")
    if r.status_code >= 300:
        kind = kind_for_status(r.status_code)
        why = f"count HTTP {r.status_code}"
        return Counted(None, "tokenizer", failure=failure(kind, status=r.status_code, reason=why))
    return None


def _field(r: httpx.Response, key: str, kind: type) -> Any:
    try:
        body = r.json()
    except ValueError:
        return None
    got = body.get(key) if isinstance(body, dict) else None
    return got if isinstance(got, kind) else None


def _unreadable(why: str) -> Counted:
    return Counted(None, "tokenizer", failure=failure("invalid_output", reason=why))


__all__ = [
    "DEADLINE_S",
    "LOADING",
    "LlamaCppProbe",
    "LlamaCppTokenCounter",
    "ServerProps",
    "props_from",
    "read_props",
]
