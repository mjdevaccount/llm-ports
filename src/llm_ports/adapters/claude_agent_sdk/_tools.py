"""A list of `ports.Tool` as in-process tools for the Claude Agent SDK (extra `[agent-sdk]`).

The same `Tool` the `Chat` port runs and `adapters.mcp` serves is projected onto the SDK's
`SdkMcpTool`, and `sdk_server` wraps the list in the SDK's in-process MCP server
(`create_sdk_mcp_server`) for `ClaudeAgentOptions.mcp_servers`. Every call dispatches through
`call.tools.run_tool`.

Example:
    ```{.python test="skip"}
    server = sdk_server("tools", TOOLS, tool_output_chars=4000, on_call=ledger)
    options = ClaudeAgentOptions(mcp_servers={"tools": server}, allowed_tools=allowed_names("tools", TOOLS))
    ```

Invariants:
    - The SDK is sent each tool's declared `parameters`; a schema without `properties` gets an
      empty one, so the SDK reads it as JSON Schema and not as a name-to-type map.
    - The handler's failure is an error result (`is_error: true`) with the `run_tool` text, which
      the agent loop shows the model; it never raises into the SDK.
    - The output is sent as one text block. The boundary marker is off by default, as in
      `adapters.mcp`; `mark=True` adds it for untrusted tools.
    - `allowed_names` spells the SDK's `mcp__<server>__<tool>` names for exactly the projected list.
    - Two tools with one name are refused at projection.

Rationale: ADR-0033.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from llm_ports._extras import extra
from llm_ports.call.tools import ToolHook, distinct, run_tool, sent_text
from llm_ports.ports import Tool

with extra("agent-sdk"):
    from claude_agent_sdk import McpSdkServerConfig, SdkMcpTool, create_sdk_mcp_server


def _schema(tool: Tool) -> dict[str, Any]:
    schema = dict(tool.parameters)
    schema.setdefault("properties", {})
    return schema


def _project(tool: Tool, *, tool_output_chars: int | None, on_call: ToolHook | None, mark: bool) -> SdkMcpTool[Any]:
    async def handler(args: Mapping[str, Any] | None) -> dict[str, Any]:
        run = await run_tool(
            tool, args, max_output_chars=tool_output_chars, runtime="claude_agent_sdk", on_call=on_call
        )
        return {
            "content": [{"type": "text", "text": sent_text(tool, run, mark=mark)}],
            "is_error": run.output.is_error,
        }

    return SdkMcpTool(name=tool.name, description=tool.description, input_schema=_schema(tool), handler=handler)


def sdk_tools(
    tools: Iterable[Tool],
    *,
    tool_output_chars: int | None = None,
    on_call: ToolHook | None = None,
    mark: bool = False,
) -> list[SdkMcpTool[Any]]:
    """Project `tools` onto the SDK's `SdkMcpTool`, in order.

    Args:
        tools: The tools to serve.
        tool_output_chars: The output budget for a tool that sets no `max_output_chars`; None
            sends the output whole.
        on_call: Called once per call with its `ToolRun` (runtime `"claude_agent_sdk"`).
        mark: Wrap an untrusted tool's output in the boundary marker.

    Returns:
        One SDK tool per `Tool`.

    Raises:
        ValueError: Two tools share a name.
    """
    return [_project(tool, tool_output_chars=tool_output_chars, on_call=on_call, mark=mark) for tool in distinct(tools)]


def sdk_server(
    name: str,
    tools: Iterable[Tool],
    *,
    version: str = "1.0.0",
    tool_output_chars: int | None = None,
    on_call: ToolHook | None = None,
    mark: bool = False,
) -> McpSdkServerConfig:
    """The SDK's in-process MCP server serving `tools`; the other arguments are `sdk_tools`'.

    Args:
        name: The server's name, the key under `ClaudeAgentOptions.mcp_servers`.
        tools: The tools to serve.
        version: The server's reported version.
        tool_output_chars: As in `sdk_tools`.
        on_call: As in `sdk_tools`.
        mark: As in `sdk_tools`.

    Raises:
        ValueError: Two tools share a name.
    """
    projected = sdk_tools(tools, tool_output_chars=tool_output_chars, on_call=on_call, mark=mark)
    return create_sdk_mcp_server(name=name, version=version, tools=projected)


def allowed_names(server: str, tools: Iterable[Tool]) -> list[str]:
    """The SDK's tool names (`mcp__<server>__<tool>`) for `tools` served as `server`. Pure."""
    return [f"mcp__{server}__{t.name}" for t in tools]


__all__ = ["allowed_names", "sdk_server", "sdk_tools"]
