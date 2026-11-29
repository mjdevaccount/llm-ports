"""`adapters.mcp`: a `Tool` list served over MCP, through a real in-process client session."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

import mcp
import pytest
from mcp.server.mcpserver import Context, MCPServer

from llm_ports.adapters.mcp import mcp_server, mcp_tools
from llm_ports.call.tools import ToolRun, mark_untrusted
from llm_ports.ports import Tool, ToolOutput

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sym": {"type": "string", "description": "the key"},
        "days": {"type": "integer"},
        "ratio": {"type": "number"},
        "deep": {"type": "boolean"},
        "max-n": {"type": "integer"},
        "from": {"type": "string"},
        "free": {},
    },
    "required": ["sym"],
}


async def _echo(args: Mapping[str, Any]) -> ToolOutput:
    return ToolOutput(content=json.dumps(dict(args), sort_keys=True))


async def _raises(args: Mapping[str, Any]) -> ToolOutput:
    raise ValueError("no such key")


ECHO = Tool("echo", "Echo the arguments.", SCHEMA, _echo)
BOOM = Tool("boom", "Always fails.", {"type": "object", "properties": {}}, _raises)


async def _call(server: Any, name: str, args: dict[str, Any]) -> Any:
    async with mcp.Client(server) as client:
        return await client.call_tool(name, args)


async def test_tools_list_advertises_the_declared_schema_verbatim_in_order() -> None:
    async with mcp.Client(mcp_server("t", [ECHO, BOOM])) as client:
        listed = (await client.list_tools()).tools
    assert [t.name for t in listed] == ["echo", "boom"]
    assert listed[0].input_schema == SCHEMA and listed[0].description == "Echo the arguments."


async def test_arguments_are_coerced_to_their_json_types_and_odd_names_survive() -> None:
    seen: list[ToolRun] = []
    server = mcp_server("t", [ECHO], on_call=seen.append)
    res = await _call(server, "echo", {"sym": "a", "days": "5", "ratio": 2, "deep": True, "max-n": 3, "from": "x"})
    assert not res.is_error
    assert json.loads(res.content[0].text) == {"sym": "a", "days": 5, "ratio": 2, "deep": True, "max-n": 3, "from": "x"}
    assert type(seen[0].args["ratio"]) is int  # a JSON number that is whole stays an int
    assert seen[0].runtime == "mcp"


async def test_an_optional_null_is_left_out_so_the_handler_default_applies() -> None:
    res = await _call(mcp_server("t", [ECHO]), "echo", {"sym": "a", "days": None})
    assert json.loads(res.content[0].text) == {"sym": "a"}


async def test_an_untyped_property_passes_as_given() -> None:
    res = await _call(mcp_server("t", [ECHO]), "echo", {"sym": "a", "free": {"k": [1, 2]}})
    assert json.loads(res.content[0].text)["free"] == {"k": [1, 2]}


async def test_a_call_that_fails_validation_never_reaches_the_handler_or_the_hook() -> None:
    seen: list[ToolRun] = []
    res = await _call(mcp_server("t", [ECHO], on_call=seen.append), "echo", {"days": 1})
    assert res.is_error and "sym" in res.content[0].text
    assert seen == []


async def test_a_handler_failure_is_an_error_result_not_a_protocol_error() -> None:
    res = await _call(mcp_server("t", [BOOM]), "boom", {})
    assert res.is_error and res.content[0].text == "ValueError: no such key"


async def test_the_budget_and_the_marker_apply() -> None:
    long = Tool("echo", "Echo.", SCHEMA, _echo)
    res = await _call(mcp_server("t", [long], tool_output_chars=40), "echo", {"sym": "x" * 200})
    assert len(res.content[0].text) <= 40 and "chars omitted]" in res.content[0].text
    res = await _call(mcp_server("t", [long], mark=True), "echo", {"sym": "x"})
    assert res.content[0].text == mark_untrusted("echo", '{"sym": "x"}')


async def test_the_request_hook_sees_the_sdk_context_and_cannot_fail_the_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: list[tuple[str, bool]] = []
    await _call(
        mcp_server("t", [ECHO], on_request=lambda n, c: seen.append((n, isinstance(c, Context)))), "echo", {"sym": "a"}
    )
    assert seen == [("echo", True)]

    def broken(name: str, ctx: Any) -> None:
        raise RuntimeError("counter down")

    with caplog.at_level(logging.ERROR, logger="llm_ports.adapters.mcp"):
        res = await _call(mcp_server("t", [ECHO], on_request=broken), "echo", {"sym": "a"})
    assert not res.is_error and "request hook raised for 'echo'" in caplog.text


async def test_a_property_named_like_the_context_parameter_is_still_an_argument() -> None:
    schema = {"type": "object", "properties": {"mcp_context": {"type": "string"}}}
    res = await _call(mcp_server("t", [Tool("echo", "Echo.", schema, _echo)]), "echo", {"mcp_context": "v"})
    assert json.loads(res.content[0].text) == {"mcp_context": "v"}


def test_two_tools_with_one_name_are_refused() -> None:
    with pytest.raises(ValueError, match="two tools are named 'echo'"):
        mcp_tools([ECHO, ECHO])


async def test_projected_tools_compose_with_the_sdks_own_registration() -> None:
    server = MCPServer("t", tools=mcp_tools([ECHO]))

    @server.tool()
    async def extra(x: int) -> str:
        return str(x)

    async with mcp.Client(server) as client:
        assert [t.name for t in (await client.list_tools()).tools] == ["echo", "extra"]
