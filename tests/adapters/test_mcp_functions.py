"""`adapters.mcp.FunctionTools`: typed functions served with the SDK's own schema and result shape."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import mcp
import pytest
from mcp.server.mcpserver import Context, MCPServer
from mcp_types import ToolAnnotations

from llm_ports.adapters.mcp import ADDITIVE, DESTRUCTIVE, READ_ONLY, FunctionTools, mcp_server
from tests.adapters._tools import echo


def balance(year: int, note: str | None = None) -> dict[str, Any]:
    """The balance for a year."""
    return {"year": year, "note": note}


def history(limit: int = 2) -> list[dict[str, int]]:
    """Recent entries, newest first."""
    return [{"n": n} for n in range(limit)]


def refuse(key: str) -> dict[str, Any]:
    """Always fails."""
    raise ValueError(f"no such key {key}")


def who(ctx: Context[Any, Any]) -> str:
    """The client's name."""
    params = ctx.session.client_params
    return params.client_info.name if params is not None else "?"


def _surface(wrap: Callable[..., Any] | None = None) -> FunctionTools:
    surface = FunctionTools(wrap=wrap)
    surface.tool(READ_ONLY)(balance)
    surface.tool(READ_ONLY)(history)
    surface.tool(DESTRUCTIVE)(refuse)
    surface.tool(ADDITIVE, name="whoami")(who)
    return surface


def _sdk_server() -> MCPServer[Any]:
    """The same four functions registered with the SDK's own decorator: the parity reference."""
    server: MCPServer[Any] = MCPServer("t")
    server.tool(annotations=READ_ONLY)(balance)
    server.tool(annotations=READ_ONLY)(history)
    server.tool(annotations=DESTRUCTIVE)(refuse)
    server.tool(name="whoami", annotations=ADDITIVE)(who)
    return server


async def _listing_and_results(server: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls = [("balance", {"year": 2026}), ("history", {}), ("refuse", {"key": "k"}), ("whoami", {})]
    async with mcp.Client(server) as client:
        listed = [t.model_dump(mode="json") for t in (await client.list_tools()).tools]
        results = [(await client.call_tool(n, a)).model_dump(mode="json") for n, a in calls]
    return listed, results


async def test_the_listing_and_every_result_are_the_sdk_decorators_own() -> None:
    assert await _listing_and_results(mcp_server("t", functions=_surface())) == await _listing_and_results(
        _sdk_server()
    )


async def test_a_dict_result_is_structured_and_a_failure_is_an_error_result() -> None:
    async with mcp.Client(mcp_server("t", functions=_surface())) as client:
        ok = await client.call_tool("balance", {"year": 2026})
        bad = await client.call_tool("refuse", {"key": "k"})
        listed = {t.name: t for t in (await client.list_tools()).tools}
    assert ok.structured_content == {"year": 2026, "note": None} and not ok.is_error
    assert bad.is_error and bad.content[0].text == "Error executing tool refuse"  # the SDK's own text
    assert listed["balance"].annotations == READ_ONLY and listed["refuse"].annotations == DESTRUCTIVE
    assert "ctx" not in listed["whoami"].input_schema.get("properties", {})


async def test_wrap_guards_every_registered_function_and_keeps_its_schema() -> None:
    calls: list[str] = []

    def guarded(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            calls.append(fn.__name__)
            return fn(*args, **kwargs)

        return inner

    surface = _surface(wrap=guarded)
    async with mcp.Client(mcp_server("t", functions=surface)) as client:
        await client.call_tool("balance", {"year": 1})
        await client.call_tool("history", {})
    assert calls == ["balance", "history"]
    assert [t.parameters for t in surface.mcp_tools()] == [t.parameters for t in _surface().mcp_tools()]


def test_the_decorator_returns_the_wrapped_function() -> None:
    def doubled(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            return 2 * fn(*args, **kwargs)

        return inner

    def add(a: int, b: int = 1) -> int:
        return a + b

    assert FunctionTools(wrap=doubled).tool(READ_ONLY)(add)(3) == 8


def test_a_tool_without_hints_or_with_a_taken_name_is_refused() -> None:
    surface = FunctionTools()
    with pytest.raises(TypeError, match="ToolAnnotations"):
        surface.tool(None)(balance)  # type: ignore[arg-type]  # the refusal under test
    surface.tool(READ_ONLY)(balance)
    with pytest.raises(ValueError, match="two tools are named 'balance'"):
        surface.tool(ToolAnnotations(read_only_hint=True))(balance)


async def test_tools_and_functions_serve_together_in_order_and_may_not_share_a_name() -> None:
    async with mcp.Client(
        mcp_server("t", [echo({"type": "object", "properties": {}})], functions=_surface(), instructions="read first")
    ) as client:
        names = [t.name for t in (await client.list_tools()).tools]
        assert client.instructions == "read first"
    assert names == ["echo", "balance", "history", "refuse", "whoami"]

    clash = FunctionTools()
    clash.tool(READ_ONLY, name="echo")(balance)
    with pytest.raises(ValueError, match="two tools are named 'echo'"):
        mcp_server("t", [echo({"type": "object", "properties": {}})], functions=clash)
