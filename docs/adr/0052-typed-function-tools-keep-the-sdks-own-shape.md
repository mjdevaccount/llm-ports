---
status: accepted
date: 2026-12-03
---

# Typed function tools keep the SDK's own shape: `FunctionTools` beside the `Tool` projection

## Context and problem statement

ADR-0033 projects a declared `ports.Tool` onto `MCPServer` and turned down
`MCPServer.add_tool(fn)` for that path: a declared schema must be the one every runtime sees.

Many MCP surfaces are not declared tools. They are a set of typed Python functions, each returning
a dict or a list, served only over MCP. The SDK's `MCPServer.tool()` decorator derives each one's
input schema from its signature, an output schema from its return annotation, and sends a dict
result as `structuredContent` as well as text. A client, and any contract snapshot of the
server's `tools/list`, reads all three.

Re-declaring such a surface as `Tool`s would change every schema (titles, `anyOf` for an optional,
the output schema) and every result (text only), so a server moving onto the library would not
serve the same tools. Leaving it on the bare decorator leaves the same three things written per
surface: the hints (`readOnlyHint`, `destructiveHint`, ...), which an MCP contract gate may require
on every tool; one guard stacked under every decorator by hand (a lock, a refusal on a store that
is not the record), which a new tool can forget; and the duplicate-name check.

## Decision

1. **`FunctionTools` collects typed functions; the SDK builds each tool.** `FunctionTools(wrap=)`
   is a decorator registry: `@surface.tool(hints, name=None)` builds the tool with
   `mcp.server.mcpserver.tools.Tool.from_function`, the call `MCPServer.tool()` makes, so the
   input schema, output schema, structured result and error text are the SDK decorator's own. A
   function may take the SDK `Context`.
2. **Hints are required.** `tool()` takes a `ToolAnnotations` positionally and refuses anything
   else; `READ_ONLY`, `ADDITIVE` and `DESTRUCTIVE` are the three closed-world presets.
3. **One guard for the whole set.** `wrap` is applied to every function at registration, before
   the tool is built, and the decorator returns the wrapped function. A guard that keeps the
   signature (`functools.wraps`) leaves the schema unchanged.
4. **One server for both paths.** `mcp_server(name, tools=(), *, functions=None, instructions=None,
   ..., **options)` serves projected `Tool`s first, then the function tools, refuses a name used
   twice across both, and passes `options` (`auth`, `token_verifier`, ...) to `MCPServer` as given.

## Consequences

- A surface moves onto the library with its `tools/list` and its results unchanged; the test
  pins that against the SDK decorator's own server.
- A function tool is not a `Tool`: it does not run through `run_tool`, so it has no timeout or
  output budget from the library, and a raising function is the SDK's error result
  (`Error executing tool <name>`). A surface that needs those declares `Tool`s instead.

## Considered options

- **Re-declare each function as a `Tool`.** One schema source for every runtime, but every
  schema and every result changes, and the output schema is lost.
- **Leave each surface on `MCPServer.tool()`.** No change, and the hints, the guard and the
  duplicate check stay written once per surface.
- **Derive a `Tool` from a function.** It would re-implement the SDK's signature-to-model code to
  reach the same schema, and drift from it on the next SDK release.
