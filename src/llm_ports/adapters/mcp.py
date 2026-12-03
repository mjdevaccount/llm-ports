"""A list of `ports.Tool` served as an MCP server (extra `[mcp]`, the MCP Python SDK's `MCPServer`).

The same `Tool` the `Chat` port runs is projected onto the SDK's tool type, so one declared list
serves a model through `Chat`, an MCP client (stdio or streamable HTTP) and the Claude Agent SDK
(`adapters.claude_agent_sdk`). Every call dispatches through `call.tools.run_tool`.

A surface that is a set of typed Python functions, not `Tool`s, is collected by `FunctionTools`:
each function declares its hints (`READ_ONLY`, `ADDITIVE`, `DESTRUCTIVE` or its own), one `wrap`
guard is applied to every function, and the SDK's own `Tool.from_function` builds each tool, so its
schema, its output schema and its structured result are exactly those `MCPServer.tool()` gives.

Example:
    ```{.python test="skip"}
    server = mcp_server("tools", TOOLS, tool_output_chars=4000, on_call=ledger)
    server.run()  # stdio; or mount server.streamable_http_app()

    surface = FunctionTools(wrap=guarded)

    @surface.tool(READ_ONLY)
    def balance(year: int) -> dict[str, str]: ...

    mcp_server("tools", functions=surface).run()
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
    - Two tools with one name are refused at projection, across `tools` and `functions` too.
    - A function tool declares its hints: registering one without a `ToolAnnotations` is refused,
      and `wrap` is applied to every function the set holds, so a new tool inherits the guard by
      being registered.

Rationale: ADR-0033, ADR-0051.
"""

from __future__ import annotations

import inspect
import keyword
import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Annotated, Any, TypeVar, cast

from pydantic import Field

from llm_ports._extras import extra
from llm_ports.call.tools import ToolHook, distinct, run_tool, sent_text
from llm_ports.ports import Tool

with extra("mcp"):
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.server.mcpserver.tools import Tool as MCPTool
    from mcp_types import CallToolResult, TextContent, ToolAnnotations

_log = logging.getLogger("llm_ports.adapters.mcp")

#: Per call, before dispatch: the tool's name and the SDK `Context` of the request that carried it.
RequestHook = Callable[[str, "Context[Any, Any]"], None]

_F = TypeVar("_F", bound=Callable[..., Any])

#: A function decorator applied to every function a `FunctionTools` holds; it must keep the
#: signature visible to `inspect.signature` (`functools.wraps` does).
Wrap = Callable[[Callable[..., Any]], Callable[..., Any]]

#: Only reads: a client may call it without asking.
READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
#: Adds a record, or fills a field that was empty; never alters one that exists.
ADDITIVE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
#: Changes, replaces, retires or removes something that exists, or acts on the host.
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)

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


class FunctionTools:
    """Typed functions served as MCP tools, each with its declared hints, all behind one guard.

    Each registration builds its tool with the SDK's `Tool.from_function`, the call
    `MCPServer.tool()` makes, so a function's input schema, output schema and structured result
    are the ones the SDK's own decorator gives it. A function may take the SDK `Context`.

    Args:
        wrap: Applied to every function at registration, before the tool is built; None for none.

    Invariants:
        - Order is registration order.
        - Every tool carries a `ToolAnnotations`; there is no default.
    """

    def __init__(self, *, wrap: Wrap | None = None) -> None:
        self._wrap = wrap
        self._tools: dict[str, MCPTool] = {}

    def tool(self, hints: ToolAnnotations, *, name: str | None = None) -> Callable[[_F], _F]:
        """Register the decorated function as a tool; the decorator returns it wrapped.

        Args:
            hints: The tool's annotations (`READ_ONLY`, `ADDITIVE`, `DESTRUCTIVE` or its own).
            name: The tool's name; the function's own name when None.

        Returns:
            A decorator that registers the function and returns it with `wrap` applied.

        Raises:
            TypeError: `hints` is not a `ToolAnnotations`.
            ValueError: A tool with that name is already registered.
        """
        if not isinstance(hints, ToolAnnotations):
            raise TypeError(f"tool hints must be a ToolAnnotations, not {type(hints).__name__}")

        def register(fn: _F) -> _F:
            tool_name = name or fn.__name__
            if tool_name in self._tools:
                raise ValueError(f"two tools are named {tool_name!r}")
            served = self._wrap(fn) if self._wrap is not None else fn
            self._tools[tool_name] = MCPTool.from_function(served, name=tool_name, annotations=hints)
            return cast("_F", served)

        return register

    def mcp_tools(self) -> list[MCPTool]:
        """The registered tools, as the SDK's tool type, in registration order."""
        return list(self._tools.values())


def mcp_server(
    name: str,
    tools: Iterable[Tool] = (),
    *,
    functions: FunctionTools | None = None,
    instructions: str | None = None,
    tool_output_chars: int | None = None,
    on_call: ToolHook | None = None,
    on_request: RequestHook | None = None,
    mark: bool = False,
    **options: Any,
) -> MCPServer[Any]:
    """An `MCPServer` serving `tools`, then `functions`; the `Tool` arguments are `mcp_tools`'.

    More tools, resources or prompts may be added to it with the SDK's own decorators.

    Args:
        name: The server's name.
        tools: `Tool`s to project.
        functions: Typed function tools, served after `tools`.
        instructions: The server's instructions to a client.
        tool_output_chars: As `mcp_tools`.
        on_call: As `mcp_tools`.
        on_request: As `mcp_tools`.
        mark: As `mcp_tools`.
        **options: Passed to `MCPServer` as given (`auth`, `token_verifier`, ...).

    Raises:
        ValueError: Two tools share a name.
    """
    projected = mcp_tools(tools, tool_output_chars=tool_output_chars, on_call=on_call, on_request=on_request, mark=mark)
    projected += functions.mcp_tools() if functions is not None else []
    seen: set[str] = set()
    for tool in projected:
        if tool.name in seen:
            raise ValueError(f"two tools are named {tool.name!r}")
        seen.add(tool.name)
    return MCPServer(name, instructions=instructions, tools=projected, **options)


__all__ = [
    "ADDITIVE",
    "DESTRUCTIVE",
    "READ_ONLY",
    "FunctionTools",
    "RequestHook",
    "Wrap",
    "mcp_server",
    "mcp_tools",
]
