"""adapters.litellm_proxy.routes: the per-route auth probe, every verdict in every direction.

The bodies are the shapes measured on live LiteLLM proxies: 1.91 (`openai_api`, `anthropic_api`,
`huggingface_tokenizer`, Gemini's empty type) and 1.109 (the proxy's own no-key 401).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from llm_ports.adapters.litellm_proxy import routes as r
from llm_ports.adapters.litellm_proxy.routes import GatewayConfig, RouteAuthProbe, RouteResult

INFO = [
    {"model_name": "local-chat", "litellm_params": {"model": "openai/local-chat", "api_base": "http://srv"}},
    {"model_name": "gpt-x", "litellm_params": {"model": "openai/gpt-x"}, "model_info": {"mode": "chat"}},
    {"model_name": "embed-x", "litellm_params": {"model": "openai/e"}, "model_info": {"mode": "embedding"}},
    {"model_name": "claude-x", "litellm_params": {"model": "anthropic/claude-x"}, "model_info": {"mode": "chat"}},
]
CFG = GatewayConfig(base_url="http://gw.test:4000/", api_key=SecretStr("sk-test"))


def test_only_vendor_chat_routes_are_selected() -> None:
    assert r.vendor_chat_routes(INFO) == ["claude-x", "gpt-x"]


def test_config_joins_paths_and_sends_the_bearer_only_when_set() -> None:
    assert CFG.url("/v1/models") == "http://gw.test:4000/v1/models"
    assert CFG.headers()["Authorization"] == "Bearer sk-test"
    assert "Authorization" not in GatewayConfig(base_url="http://x", api_key=SecretStr("")).headers()
    assert "sk-test" not in repr(CFG)


@pytest.mark.parametrize(
    ("code", "body", "verdict"),
    [
        (200, {"tokenizer_type": "openai_api", "error": False}, "ok"),
        (200, {"tokenizer_type": "anthropic_api", "error": False}, "ok"),
        (200, {"tokenizer_type": "huggingface_tokenizer", "error": False}, "keyless"),
        (200, {"tokenizer_type": "openai_tokenizer"}, "keyless"),
        (200, {"tokenizer_type": "v2", "error": False}, "unknown"),  # unmeasured: never keyless
        (200, {"total_tokens": 8}, "unknown"),
        (200, {"total_tokens": 2, "tokenizer_type": "", "original_response": {"totalTokens": 2}}, "ok"),
        (200, {"tokenizer_type": "", "original_response": {"error": "x"}}, "unknown"),
        (200, {"tokenizer_type": "", "original_response": None}, "unknown"),
        (200, {"tokenizer_type": "huggingface_tokenizer", "original_response": {"totalTokens": 2}}, "keyless"),
        (401, {"error": {"message": "invalid x-api-key"}}, "auth_failed"),
        (
            401,
            {"error": {"message": "No Anthropic API key is set for model claude-x, so tokens can't be counted."}},
            "keyless",
        ),
        (
            401,
            {"error": {"message": "No OpenAI API key is set for model gpt-x, so tokens can't be counted."}},
            "keyless",
        ),
        (401, {"error": {"message": "No Azure OpenAI API key is set for model gpt-x."}}, "keyless"),
        (401, {"error": {"message": "AnthropicException - invalid x-api-key"}}, "auth_failed"),
        (403, None, "auth_failed"),
        (200, {"tokenizer_type": "anthropic_api", "error": True, "status_code": 401}, "auth_failed"),
        (200, {"tokenizer_type": "anthropic_api", "error": True, "status_code": 529}, "unknown"),
        (500, {"error": "boom"}, "unknown"),
        (200, None, "unknown"),
    ],
)
def test_judge_count(code: int, body: object, verdict: str) -> None:
    assert r.judge_count(code, body)[0] == verdict


def test_summarise_zero_routes_is_unknown_never_ok() -> None:
    ra = r.summarise_routes({}, None)
    assert ra.status == "unknown" and ra.reason is not None and "nothing was probed" in ra.reason


def test_summarise_a_degraded_route_outranks_an_unprobed_one() -> None:
    ra = r.summarise_routes({"a": RouteResult("keyless", ""), "b": RouteResult("unknown", "")}, None)
    assert (ra.status, ra.keyless, ra.unknown, ra.dead) == ("warn", ("a",), ("b",), frozenset({"a"}))
    d = ra.as_dict()
    assert d["routes"] == {"a": {"verdict": "keyless", "detail": ""}, "b": {"verdict": "unknown", "detail": ""}}
    assert d["keyless"] == ["a"] and isinstance(d["probed_at"], str)


def _gateway(
    by_model: dict[str, tuple[int, Any]],
    *,
    info_status: int = 200,
    info: list[Any] | None = None,
    seen: list[str] | None = None,
) -> httpx.MockTransport:
    def _h(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(f"{req.method} {req.url.path}")
        if req.url.path == r.INFO_PATH:
            return httpx.Response(info_status, json={"data": INFO if info is None else info})
        assert req.url.params.get("call_endpoint") == "true"  # without it nothing reaches the vendor
        assert req.headers["Authorization"] == "Bearer sk-test"
        code, body = by_model[json.loads(req.content)["model"]]
        return httpx.Response(code, json=body)

    return httpx.MockTransport(_h)


async def test_read_names_the_keyless_route_and_passes_the_keyed_one() -> None:
    seen: list[str] = []
    p = RouteAuthProbe(
        CFG,
        transport=_gateway(
            {
                "gpt-x": (200, {"tokenizer_type": "openai_api"}),
                "claude-x": (200, {"tokenizer_type": "huggingface_tokenizer"}),
            },
            seen=seen,
        ),
    )
    ra = await p.read()
    assert (ra.status, ra.keyless, ra.auth_failed) == ("warn", ("claude-x",), ())
    assert ra.degraded_reason() is not None and "claude-x" in ra.degraded_reason()  # type: ignore[operator]  # narrowed above
    assert await p.verdict("claude-x") == "keyless"
    assert await p.verdict("local-chat") is None  # a self-hosted route is not probed
    assert seen.count("GET /v1/model/info") == 1  # cached


async def test_every_route_authenticating_is_ok_and_cached_long() -> None:
    now = [0.0]
    p = RouteAuthProbe(
        CFG,
        clock=lambda: now[0],
        transport=_gateway(
            {"gpt-x": (200, {"tokenizer_type": "openai_api"}), "claude-x": (200, {"tokenizer_type": "anthropic_api"})}
        ),
    )
    ra = await p.read()
    assert (ra.status, ra.degraded_reason()) == ("ok", None)
    now[0] = 599.0
    assert p.cached() is ra
    now[0] = 601.0
    assert p.cached() is None


async def test_a_degraded_roll_up_is_cached_short() -> None:
    now = [0.0]
    p = RouteAuthProbe(
        CFG,
        clock=lambda: now[0],
        transport=_gateway(
            {"gpt-x": (401, {"error": "bad key"}), "claude-x": (200, {"tokenizer_type": "anthropic_api"})}
        ),
    )
    ra = await p.read()
    assert (ra.status, ra.auth_failed) == ("warn", ("gpt-x",))
    now[0] = 61.0
    assert p.cached() is None


async def test_unreadable_model_info_is_unknown_never_green() -> None:
    ra = await RouteAuthProbe(CFG, transport=_gateway({}, info_status=401)).read()
    assert (ra.status, dict(ra.routes), ra.reason) == ("unknown", {}, "model info HTTP 401")


async def test_an_unreachable_proxy_never_raises_and_names_only_the_error_type() -> None:
    def _refuse(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret-bearing message")

    p = RouteAuthProbe(CFG, transport=httpx.MockTransport(_refuse))
    ra = await p.read()
    assert ra.status == "unknown" and ra.reason == "probe_error: ConnectError"
    assert await p.verdict("claude-x") is None


@pytest.mark.parametrize("info", [[], [INFO[0]]], ids=["data-empty", "only-api_base-routes"])
async def test_zero_routes_probed_is_unknown(info: list[Any]) -> None:
    ra = await RouteAuthProbe(CFG, transport=_gateway({}, info=info)).read()
    assert ra.status == "unknown" and ra.reason is not None and "nothing was probed" in ra.reason


async def test_concurrent_callers_on_a_cold_cache_share_one_probe() -> None:
    seen: list[str] = []
    p = RouteAuthProbe(
        CFG,
        transport=_gateway(
            {"gpt-x": (200, {"tokenizer_type": "openai_api"}), "claude-x": (200, {"tokenizer_type": "anthropic_api"})},
            seen=seen,
        ),
    )
    got = await asyncio.gather(*(p.read() for _ in range(5)))
    assert all(g is got[0] for g in got)
    assert seen.count("GET /v1/model/info") == 1 and seen.count("POST /utils/token_counter") == 2


def _slow(delay: float) -> httpx.MockTransport:
    async def _h(req: httpx.Request) -> httpx.Response:
        if req.url.path == r.INFO_PATH:
            return httpx.Response(200, json={"data": INFO})
        await asyncio.sleep(delay)
        return httpx.Response(200, json={"tokenizer_type": "huggingface_tokenizer"})

    return httpx.MockTransport(_h)


async def test_the_budget_bounds_the_whole_batch() -> None:
    t0 = time.monotonic()
    ra = await RouteAuthProbe(CFG, budget_s=0.2, transport=_slow(5)).read()
    assert time.monotonic() - t0 < 1.0
    assert ra.status == "unknown" and ra.reason == "probe_error: TimeoutError"


async def test_an_impatient_caller_gets_an_uncached_unknown_and_the_probe_lands() -> None:
    p = RouteAuthProbe(CFG, transport=_slow(0.2))
    ra = await p.read(timeout=0.02)
    assert ra.status == "unknown" and ra.reason is not None and "not cached" in ra.reason
    assert p.cached() is None
    full = await p.read()  # waits the probe's own budget and joins the running task
    assert full.keyless == ("claude-x", "gpt-x") and p.cached() is full


async def test_the_judge_and_selector_are_injected() -> None:
    p = RouteAuthProbe(
        CFG,
        select=lambda info: ["local-chat"],
        judge=lambda code, body: ("auth_failed", f"custom {code}"),
        transport=_gateway({"local-chat": (200, {})}),
    )
    ra = await p.read()
    assert ra.auth_failed == ("local-chat",) and ra.routes["local-chat"].detail == "custom 200"


async def test_every_probe_carries_messages_and_gemini_contents() -> None:
    bodies: list[dict[str, Any]] = []

    def _h(req: httpx.Request) -> httpx.Response:
        if req.url.path == r.INFO_PATH:
            return httpx.Response(200, json={"data": INFO})
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"tokenizer_type": "openai_api"})

    await RouteAuthProbe(CFG, transport=httpx.MockTransport(_h)).read()
    assert bodies and all(b["messages"] and b["contents"][0]["parts"] for b in bodies)
