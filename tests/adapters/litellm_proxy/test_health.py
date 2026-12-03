"""adapters.litellm_proxy.health: the status ladder, in both directions for every rung."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import httpx
import pytest

from llm_ports.adapters.litellm_proxy.health import GatewayHealthProbe
from llm_ports.adapters.litellm_proxy.routes import (
    GatewayConfig,
    RouteAuth,
    RouteAuthProbe,
    RouteResult,
    summarise_routes,
)

CFG = GatewayConfig(base_url="http://gw.test:4000")
REQUIRED = {"local-chat", "gpt-x"}


class _FixedRoutes(RouteAuthProbe):
    """A route probe that answers a fixed roll-up (the probe itself is tested in test_routes)."""

    def __init__(self, ra: RouteAuth) -> None:
        super().__init__(CFG)
        self.ra = ra

    async def read(self, *, timeout: float | None = None) -> RouteAuth:
        return self.ra


def _ok_routes() -> _FixedRoutes:
    return _FixedRoutes(summarise_routes({"gpt-x": RouteResult("ok", "")}, None))


def _gateway(served: list[str], *, models_status: int = 200, seen: list[str] | None = None) -> httpx.MockTransport:
    def _h(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(req.url))
        if req.url.path == "/v1/models":
            return httpx.Response(models_status, json={"data": [{"id": m} for m in served]})
        return httpx.Response(200, text='"alive"')

    return httpx.MockTransport(_h)


def _probe(
    transport: httpx.MockTransport,
    *,
    routes: RouteAuthProbe | None = None,
    bypass: Callable[[], tuple[dt.datetime, str] | None] | None = None,
) -> GatewayHealthProbe:
    return GatewayHealthProbe(
        CFG, required_models=lambda: REQUIRED, routes=routes or _ok_routes(), recent_bypass=bypass, transport=transport
    )


async def test_ok_when_alive_and_every_required_model_is_served() -> None:
    seen: list[str] = []
    h = await _probe(_gateway(["local-chat", "gpt-x", "extra"], seen=seen)).read()
    assert (h.status, h.reachable, h.missing_models, h.reason) == ("ok", True, (), None)
    assert seen == ["http://gw.test:4000/health/liveliness", "http://gw.test:4000/v1/models"]
    d = h.as_dict()
    assert d["missing_models"] == [] and d["keyless_routes"] == [] and d["routes"]["status"] == "ok"


async def test_warn_when_a_required_model_is_not_served() -> None:
    h = await _probe(_gateway(["local-chat"])).read()
    assert (h.status, h.missing_models) == ("warn", ("gpt-x",))
    assert h.reason is not None and "gpt-x" in h.reason


async def test_warn_when_the_model_list_is_unreadable() -> None:
    h = await _probe(_gateway([], models_status=401)).read()
    assert (h.status, h.missing_models, h.reason) == ("warn", None, "models probe HTTP 401")


async def test_down_when_liveliness_is_not_200() -> None:
    t = httpx.MockTransport(lambda req: httpx.Response(503))
    h = await _probe(t).read()
    assert (h.status, h.reachable, h.reason, h.routes) == ("down", False, "HTTP 503", None)


async def test_down_when_unreachable_naming_only_the_error_type() -> None:
    def _refuse(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused with detail")

    h = await _probe(httpx.MockTransport(_refuse)).read()
    assert (h.status, h.reachable, h.reason) == ("down", False, "unreachable: ConnectError")


async def test_unknown_when_the_probe_itself_breaks() -> None:
    def _boom(_r: httpx.Request) -> httpx.Response:
        raise RuntimeError("bug")

    h = await _probe(httpx.MockTransport(_boom)).read()
    assert (h.status, h.reason) == ("unknown", "probe_error: RuntimeError")


async def test_warn_after_a_recent_bypass_and_ok_once_it_ages_out() -> None:
    recent = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1)
    h = await _probe(_gateway(["local-chat", "gpt-x"]), bypass=lambda: (recent, "chat.turn")).read()
    assert h.status == "warn" and h.reason is not None and "chat.turn" in h.reason
    old = dt.datetime.now(dt.UTC) - dt.timedelta(minutes=16)
    h = await _probe(_gateway(["local-chat", "gpt-x"]), bypass=lambda: (old, "chat.turn")).read()
    assert h.status == "ok"


async def test_a_bypass_never_masks_a_worse_status() -> None:
    now = dt.datetime.now(dt.UTC)
    h = await _probe(httpx.MockTransport(lambda req: httpx.Response(503)), bypass=lambda: (now, "x")).read()
    assert (h.status, h.reason) == ("down", "HTTP 503")


async def test_a_keyless_route_we_send_warns_and_is_named() -> None:
    ra = summarise_routes({"gpt-x": RouteResult("keyless", "fell back"), "claude-x": RouteResult("ok", "")}, None)
    h = await _probe(_gateway(["local-chat", "gpt-x", "claude-x"]), routes=_FixedRoutes(ra)).read()
    assert (h.status, h.missing_models, h.as_dict()["keyless_routes"]) == ("warn", (), ["gpt-x"])
    assert h.reason is not None and "gpt-x" in h.reason


async def test_a_keyless_route_nothing_sends_is_named_but_not_folded() -> None:
    ra = summarise_routes({"gpt-x": RouteResult("ok", ""), "claude-x": RouteResult("keyless", "")}, None)
    h = await _probe(_gateway(["local-chat", "gpt-x", "claude-x"]), routes=_FixedRoutes(ra)).read()
    assert (h.status, h.as_dict()["keyless_routes"]) == ("ok", ["claude-x"])
    assert h.reason is not None and "unsent" in h.reason and "claude-x" in h.reason


async def test_a_missing_model_and_a_rejected_route_are_both_named() -> None:
    ra = summarise_routes({"claude-x": RouteResult("auth_failed", "")}, None)
    h = await _probe(_gateway(["local-chat"]), routes=_FixedRoutes(ra)).read()
    assert h.status == "warn" and h.as_dict()["rejected_routes"] == ["claude-x"]
    assert h.reason is not None and "gpt-x" in h.reason and "claude-x" in h.reason


async def test_a_route_probe_that_could_not_look_leaves_the_status_alone() -> None:
    ra = summarise_routes({}, "probe_error: ConnectError")
    h = await _probe(_gateway(["local-chat", "gpt-x"]), routes=_FixedRoutes(ra)).read()
    assert (h.status, h.as_dict()["keyless_routes"], h.as_dict()["routes"]["status"]) == ("ok", [], "unknown")


async def test_without_a_route_probe_the_route_fields_are_none() -> None:
    p = GatewayHealthProbe(CFG, required_models=lambda: REQUIRED, transport=_gateway(["local-chat", "gpt-x"]))
    d = (await p.read()).as_dict()
    assert (d["status"], d["routes"], d["keyless_routes"], d["rejected_routes"]) == ("ok", None, None, None)


@pytest.mark.parametrize("ttl_passed", [False, True])
async def test_a_reading_is_cached_for_its_ttl(ttl_passed: bool) -> None:
    now = [0.0]
    seen: list[str] = []
    p = GatewayHealthProbe(
        CFG,
        required_models=lambda: REQUIRED,
        clock=lambda: now[0],
        transport=_gateway(["local-chat", "gpt-x"], seen=seen),
    )
    first = await p.read()
    now[0] = 21.0 if ttl_passed else 19.0
    second = await p.read()
    assert (second is first) is not ttl_passed
    p.clear()
    await p.read()
    assert len(seen) == (6 if ttl_passed else 4)
