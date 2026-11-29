"""`adapters.claude_agent_sdk`: the same `Tool` list as Claude Agent SDK in-process tools.

The SDK's server instance is a plain MCP server, so a real in-process MCP client session drives
it here: the CLI binary the SDK bundles is never started.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import mcp
import pytest

from llm_ports.adapters.claude_agent_sdk import allowed_names, sdk_server, sdk_tools
from llm_ports.adapters.mcp import mcp_server
from llm_ports.call.tools import ToolRun
from llm_ports.ports import Tool, ToolOutput

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"q": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["q"],
}


async def _echo(args: Mapping[str, Any]) -> ToolOutput:
    return ToolOutput(content=json.dumps(dict(args), sort_keys=True))


async def _raises(args: Mapping[str, Any]) -> ToolOutput:
    raise ValueError("no such key")


ECHO = Tool("echo", "Echo the arguments.", SCHEMA, _echo)
BOOM = Tool("boom", "Always fails.", {"type": "object"}, _raises)


async def _call(server: Any, name: str, args: dict[str, Any]) -> Any:
    async with mcp.Client(server["instance"]) as client:
        return await client.call_tool(name, args)


async def test_the_sdk_is_sent_the_declared_schema_and_an_empty_properties_is_filled() -> None:
    async with mcp.Client(sdk_server("t", [ECHO, BOOM])["instance"]) as client:
        listed = {t.name: t.input_schema for t in (await client.list_tools()).tools}
    assert listed["echo"] == SCHEMA
    assert listed["boom"] == {"type": "object", "properties": {}}


async def test_a_call_runs_through_run_tool_with_the_budget_and_the_hook() -> None:
    seen: list[ToolRun] = []
    server = sdk_server("t", [ECHO], tool_output_chars=30, on_call=seen.append)
    res = await _call(server, "echo", {"q": "x" * 100})
    assert not res.is_error and len(res.content[0].text) <= 30
    assert seen[0].runtime == "claude_agent_sdk" and seen[0].truncated


async def test_a_handler_failure_is_an_error_result() -> None:
    res = await _call(sdk_server("t", [BOOM]), "boom", {})
    assert res.is_error and res.content[0].text == "ValueError: no such key"


async def test_one_list_answers_the_same_on_both_runtimes() -> None:
    """The point of the projection: one declaration, so the runtimes cannot drift apart."""
    calls = [("echo", {"q": "same", "n": 2}), ("boom", {})]
    async with mcp.Client(mcp_server("t", [ECHO, BOOM])) as client:
        via_mcp = [await client.call_tool(name, args) for name, args in calls]
    async with mcp.Client(sdk_server("t", [ECHO, BOOM])["instance"]) as client:
        via_sdk = [await client.call_tool(name, args) for name, args in calls]
    assert [(r.content[0].text, r.is_error) for r in via_mcp] == [(r.content[0].text, r.is_error) for r in via_sdk]
    assert [r.is_error for r in via_mcp] == [False, True]  # non-vacuous: one success, one failure


async def test_the_handler_itself_returns_the_sdk_shape() -> None:
    (projected,) = sdk_tools([ECHO])
    assert await projected.handler({"q": "a"}) == {
        "content": [{"type": "text", "text": '{"q": "a"}'}],
        "is_error": False,
    }
    assert projected.name == "echo" and projected.description == "Echo the arguments."


def test_allowed_names_spell_the_sdks_tool_names() -> None:
    assert allowed_names("edge", [ECHO, BOOM]) == ["mcp__edge__echo", "mcp__edge__boom"]


def test_two_tools_with_one_name_are_refused() -> None:
    with pytest.raises(ValueError, match="two tools are named 'echo'"):
        sdk_tools([ECHO, ECHO])
