"""A list of `ports.Tool` served as an MCP server (extra `[mcp]`, the MCP Python SDK's `MCPServer`).

The same `Tool` the `Chat` port runs is projected onto the SDK's tool type, so one declared list
serves a model through `Chat`, an MCP client (stdio or streamable HTTP) and the Claude Agent SDK
(`adapters.claude_agent_sdk`). Every call dispatches through `call.tools.run_tool`.

Example:
    ```{.python test="skip"}
    server = mcp_server("tools", TOOLS, tool_output_chars=4000, on_call=ledger)
    server.run()  # stdio; or mount server.streamable_http_app()
    ```

Invariants:
    - `tools/list` advertises each tool's declared `parameters` verbatim, so an MCP client sees the
      schema every other runtime sees.
    - Arguments are validated before dispatch: a required one must be present, and each declared
      property is coerced to its JSON type (`string`, `integer`, `number`, `boolean`, `object`,
      `array`; anything else passes as given). A call that fails validation never reaches the
      handler or the call hook; the SDK answers it as an error result naming the fields. Enums,
      bounds and formats are advertised, not enforced: they stay the handler's to check.
    - An optional argument sent as null is the same as one left out, so the handler's own default
      applies.
    - The handler's failure is an error result (`isError: true`) with the `run_tool` text; it never
      becomes a JSON-RPC protocol error.
    - The output is sent as one text block, unstructured. The boundary marker is off by default:
      an MCP result already travels in the client's tool-result channel, and a client that parses
      the text would read the marker as content. `mark=True` adds it for untrusted tools.
    - `on_request` sees the SDK `Context` of each validated call before dispatch (the transport's
      request, its principal); a hook that raises is logged and the call proceeds.
    - Two tools with one name are refused at projection.

Rationale: ADR-0033.
"""

from __future__ import annotations

import inspect
import keyword
import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Annotated, Any

from pydantic import Field

from llm_ports._extras import extra
from llm_ports.call.tools import ToolHook, distinct, run_tool, sent_text
from llm_ports.ports import Tool

with extra("mcp"):
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.server.mcpserver.tools import Tool as MCPTool
    from mcp_types import CallToolResult, TextContent

_log = logging.getLogger("llm_ports.adapters.mcp")

#: Per call, before dispatch: the tool's name and the SDK `Context` of the request that carried it.
RequestHook = Callable[[str, "Context[Any, Any]"], None]

#: The Python type a declared property is coerced to, by its JSON Schema `type`.
_JSON_TYPES: Mapping[str, Any] = {
    "string": str,
    "integer": int,
    "number": int | float,
    "boolean": bool,
    "object": dict[str, Any],
    "array": list[Any],
}


def _annotation(prop: Any) -> Any:
    kind = prop.get("type") if isinstance(prop, Mapping) else None
    return _JSON_TYPES.get(kind, Any) if isinstance(kind, str) else Any


def _is_param_name(name: str) -> bool:
    return name.isidentifier() and not keyword.iskeyword(name) and not name.startswith("_")


def _signature(tool: Tool, ctx_name: str) -> inspect.Signature:
    """A keyword-only signature for the declared properties, so the SDK's validation reads them."""
    props: Mapping[str, Any] = tool.parameters.get("properties") or {}
    required = {r for r in tool.parameters.get("required", ()) if isinstance(r, str)}
    taken = {n for n in props if _is_param_name(n)} | {ctx_name}
    params = [inspect.Parameter(ctx_name, inspect.Parameter.KEYWORD_ONLY, annotation=Context)]
    for i, (name, prop) in enumerate(props.items()):
        ann = _annotation(prop) if name in required else _annotation(prop) | None
        pname = name
        if not _is_param_name(name):  # a property no Python name can spell: keyed by an alias
            pname = next(f"arg{i}_{n}" for n in range(len(props) + 1) if f"arg{i}_{n}" not in taken)
            taken.add(pname)
            ann = Annotated[ann, Field(alias=name)]
        default = inspect.Parameter.empty if name in required else None
        params.append(inspect.Parameter(pname, inspect.Parameter.KEYWORD_ONLY, annotation=ann, default=default))
    return inspect.Signature(params)


def _context_name(tool: Tool) -> str:
    props = tool.parameters.get("properties") or {}
    name = "mcp_context"
    while name in props:
        name += "_"
    return name


def _project(
    tool: Tool,
    *,
    tool_output_chars: int | None,
    on_call: ToolHook | None,
    on_request: RequestHook | None,
    mark: bool,
) -> MCPTool:
    ctx_name = _context_name(tool)
    required = frozenset(r for r in tool.parameters.get("required", ()) if isinstance(r, str))

    async def dispatch(**kwargs: Any) -> CallToolResult:
        ctx = kwargs.pop(ctx_name, None)
        if on_request is not None and ctx is not None:
            try:
                on_request(tool.name, ctx)
            except Exception:
                _log.exception("request hook raised for %r; the call proceeds", tool.name)
        args = {k: v for k, v in kwargs.items() if v is not None or k in required}
        run = await run_tool(tool, args, max_output_chars=tool_output_chars, runtime="mcp", on_call=on_call)
        text = sent_text(tool, run, mark=mark)
        return CallToolResult(content=[TextContent(type="text", text=text)], is_error=run.output.is_error)

    dispatch.__signature__ = _signature(tool, ctx_name)  # type: ignore[attr-defined]  # read by inspect.signature
    dispatch.__name__ = dispatch.__qualname__ = tool.name  # the SDK names its argument model after it
    built = MCPTool.from_function(
        dispatch, name=tool.name, description=tool.description, context_kwarg=ctx_name, structured_output=False
    )
    return built.model_copy(update={"parameters": dict(tool.parameters)})


def mcp_tools(
    tools: Iterable[Tool],
    *,
    tool_output_chars: int | None = None,
    on_call: ToolHook | None = None,
    on_request: RequestHook | None = None,
    mark: bool = False,
) -> list[MCPTool]:
    """Project `tools` onto the MCP SDK's tool type, in order, for `MCPServer(tools=...)`.

    Args:
        tools: The tools to serve.
        tool_output_chars: The output budget for a tool that sets no `max_output_chars`; None
            sends the output whole.
        on_call: Called once per dispatched call with its `ToolRun` (runtime `"mcp"`).
        on_request: Called per validated call, before dispatch, with the tool's name and the SDK
            `Context`.
        mark: Wrap an untrusted tool's output in the boundary marker.

    Returns:
        One SDK tool per `Tool`.

    Raises:
        ValueError: Two tools share a name.
    """
    return [
        _project(tool, tool_output_chars=tool_output_chars, on_call=on_call, on_request=on_request, mark=mark)
        for tool in distinct(tools)
    ]


def mcp_server(
    name: str,
    tools: Iterable[Tool],
    *,
    tool_output_chars: int | None = None,
    on_call: ToolHook | None = None,
    on_request: RequestHook | None = None,
    mark: bool = False,
) -> MCPServer[Any]:
    """An `MCPServer` serving `tools`; the arguments are `mcp_tools`'.

    More tools, resources or prompts may be added to it with the SDK's own decorators.

    Raises:
        ValueError: Two tools share a name.
    """
    projected = mcp_tools(tools, tool_output_chars=tool_output_chars, on_call=on_call, on_request=on_request, mark=mark)
    return MCPServer(name, tools=projected)


__all__ = ["RequestHook", "mcp_server", "mcp_tools"]
