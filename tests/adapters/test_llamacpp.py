"""`adapters.llamacpp`: a llama.cpp server's own health, props and token count (ADR-0069).

Every wire is an `httpx.MockTransport` that answers in the shapes the server's README documents.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from llm_ports.adapters.llamacpp import (
    LOADING,
    LlamaCppProbe,
    LlamaCppTokenCounter,
    ServerProps,
    props_from,
    read_props,
)
from llm_ports.ports import Message, Part, Probe, TokenCounter, Tool, ToolOutput

BASE = "http://box.test:8080"
LOADING_BODY = {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}
PROPS = {
    "default_generation_settings": {"id": 0, "n_ctx": 32768, "is_processing": False},
    "total_slots": 2,
    "model_path": "/models/small.gguf",
}


def _wire(
    routes: dict[str, httpx.Response | Exception], seen: list[httpx.Request] | None = None
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        got = routes[request.url.path]
        if isinstance(got, Exception):
            raise got
        return got

    return httpx.MockTransport(handler)


def _user(text: str) -> Message:
    return Message("user", (Part("text", text=text),))


async def _noop(_a: Any) -> ToolOutput:
    return ToolOutput("")


# -- the probe ------------------------------------------------------------------------------------


def test_the_adapters_satisfy_the_ports() -> None:
    assert isinstance(LlamaCppProbe(BASE), Probe) and isinstance(LlamaCppTokenCounter(BASE), TokenCounter)
    assert "secret" not in repr(LlamaCppProbe(BASE, secret="s3cret-value"))
    assert "s3cret-value" not in repr(LlamaCppTokenCounter(BASE, secret="s3cret-value"))


async def test_a_ready_server_is_up_and_the_probe_asks_health_under_the_root() -> None:
    seen: list[httpx.Request] = []
    wire = _wire({"/health": httpx.Response(200, json={"status": "ok"})}, seen)
    got = await LlamaCppProbe(f"{BASE}/", secret="k", transport=wire).probe()
    assert (got.state, got.reason, got.models) == ("up", None, None) and got.latency_s is not None
    assert str(seen[0].url) == f"{BASE}/health" and seen[0].headers["authorization"] == "Bearer k"


async def test_a_loading_server_is_unknown_with_the_loading_reason_never_down() -> None:
    got = await LlamaCppProbe(BASE, transport=_wire({"/health": httpx.Response(503, json=LOADING_BODY)})).probe()
    assert (got.state, got.reason) == ("unknown", LOADING)


@pytest.mark.parametrize(
    ("reply", "state", "reason"),
    [
        (httpx.Response(503, json={"error": {"message": "no slots"}}), "down", "HTTP 503"),
        (httpx.Response(503, text="<html>bad gateway</html>"), "down", "HTTP 503"),
        (httpx.Response(500), "down", "HTTP 500"),
        (httpx.Response(401), "unknown", "auth: HTTP 401"),
        (httpx.Response(404), "unknown", "HTTP 404: no /health here"),
        (httpx.ConnectError("refused http://user:pw@box"), "down", "ConnectError"),
        (httpx.LocalProtocolError("bad header Bearer s3cret"), "unknown", "probe failed: LocalProtocolError"),
    ],
)
async def test_every_other_answer_reads_as_the_http_probe_reads_it(
    reply: httpx.Response | Exception, state: str, reason: str
) -> None:
    got = await LlamaCppProbe(BASE, transport=_wire({"/health": reply})).probe()
    assert (got.state, got.reason) == (state, reason), "a reason names an exception by its type only"


async def test_a_secret_that_is_not_a_header_value_sends_nothing() -> None:
    seen: list[httpx.Request] = []
    got = await LlamaCppProbe(BASE, secret="a\nb", transport=_wire({}, seen)).probe()
    assert got.state == "unknown" and not seen


def test_an_empty_base_url_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="base_url"):
        LlamaCppProbe("")
    with pytest.raises(ValueError, match="base_url"):
        LlamaCppTokenCounter("")


# -- props ----------------------------------------------------------------------------------------


async def test_props_carry_the_window_the_server_was_launched_with() -> None:
    got = await read_props(BASE, transport=_wire({"/props": httpx.Response(200, json=PROPS)}))
    assert got is not None
    assert (got.n_ctx, got.total_slots, got.model_path) == (32768, 2, "/models/small.gguf")


@pytest.mark.parametrize(
    "body",
    [{}, [], {"default_generation_settings": {"n_ctx": "big"}, "total_slots": True, "model_path": ""}, {"n_ctx": 4096}],
)
def test_a_field_the_reply_lacks_is_none_never_a_default(body: Any) -> None:
    assert props_from(body) == ServerProps()


@pytest.mark.parametrize(
    "reply",
    [httpx.Response(503, json=LOADING_BODY), httpx.Response(200, text="not json"), httpx.ConnectError("refused")],
)
async def test_props_that_cannot_be_read_are_none(reply: httpx.Response | Exception) -> None:
    assert await read_props(BASE, transport=_wire({"/props": reply})) is None


# -- the token counter ----------------------------------------------------------------------------


async def test_a_count_is_the_servers_tokenizer_over_the_servers_template() -> None:
    seen: list[httpx.Request] = []
    wire = _wire(
        {
            "/apply-template": httpx.Response(200, json={"prompt": "<s>[SYS]be brief[/SYS][INST]hi[/INST]"}),
            "/tokenize": httpx.Response(200, json={"tokens": [1, 2, 3, 4, 5, 6, 7]}),
        },
        seen,
    )
    got = await LlamaCppTokenCounter(BASE, secret="k", transport=wire).count(
        "small-chat", system="be brief", messages=[_user("hi")]
    )
    assert (got.tokens, got.method, got.failure) == (7, "tokenizer", None)
    template, tokenize = (json.loads(r.content) for r in seen)
    assert template == {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]}
    assert tokenize == {"content": "<s>[SYS]be brief[/SYS][INST]hi[/INST]", "add_special": False, "parse_special": True}
    assert all(r.headers["authorization"] == "Bearer k" for r in seen)


async def test_a_request_with_tools_or_another_model_is_unsupported_and_sends_nothing() -> None:
    seen: list[httpx.Request] = []
    counter = LlamaCppTokenCounter(BASE, models={"small-chat"}, transport=_wire({}, seen))
    tool = Tool("echo", "e", {"type": "object"}, _noop)
    with_tools = await counter.count("small-chat", system="", messages=[_user("q")], tools=(tool,))
    other = await counter.count("gpt-5-nano", system="", messages=[_user("q")])
    assert (with_tools.tokens, with_tools.method) == (None, "unsupported") == (other.tokens, other.method)
    assert not seen, "a count without the tool definitions would be an undercount presented as exact"


@pytest.mark.parametrize(
    ("routes", "method", "kind"),
    [
        ({"/apply-template": httpx.Response(404)}, "unsupported", None),
        ({"/apply-template": httpx.Response(503, json=LOADING_BODY)}, "tokenizer", "overloaded"),
        ({"/apply-template": httpx.Response(200, json={"prompt": 7})}, "tokenizer", "invalid_output"),
        ({"/apply-template": httpx.Response(200, text="nope")}, "tokenizer", "invalid_output"),
        ({"/apply-template": httpx.ConnectError("refused http://u:pw@box")}, "tokenizer", "transport"),
        (
            {"/apply-template": httpx.Response(200, json={"prompt": "p"}), "/tokenize": httpx.Response(500)},
            "tokenizer",
            "server",
        ),
        (
            {"/apply-template": httpx.Response(200, json={"prompt": "p"}), "/tokenize": httpx.Response(200, json={})},
            "tokenizer",
            "invalid_output",
        ),
    ],
)
async def test_a_count_that_fails_is_absent_never_an_estimate(
    routes: dict[str, httpx.Response | Exception], method: str, kind: str | None
) -> None:
    got = await LlamaCppTokenCounter(BASE, transport=_wire(routes)).count("m", system="", messages=[_user("q")])
    assert got.tokens is None and got.method == method
    assert (got.failure.kind if got.failure is not None else None) == kind
    if got.failure is not None:
        assert "pw@" not in got.failure.reason, "a transport error is named by its type, never quoted"
