---
status: accepted
date: 2026-11-28
---

# One tool list, every agent runtime: `Tool` projected onto MCP and the Claude Agent SDK

## Context and problem statement

`ports.Tool` (ADR-0023) is a value the `Chat` adapter runs: a JSON Schema, a coroutine handler, a
timeout, an output budget, a trust flag. The same tools are often also served to agents the
library does not drive: an MCP client over stdio or streamable HTTP, and the Claude Agent SDK,
which runs its own loop and takes tools as an in-process MCP server.

Without a projection, a consumer that serves the same tools on three runtimes writes three
registration loops. Each loop then grows its own bounds: one with a timeout and one without, one
that cuts output in the middle and one that cuts the tail, one that turns a raising tool into an
error result and one that crashes the call. A tool can also exist on one runtime and be missing on
another, and nothing notices.

Both runtimes already have the registration half. The MCP Python SDK's `MCPServer` takes a list of
its own `Tool` objects (`MCPServer(tools=...)`) and validates each call's arguments with a
pydantic model it builds from a function signature. The Claude Agent SDK's `SdkMcpTool` takes a
JSON Schema and a dict-in, dict-out handler, and `create_sdk_mcp_server` wraps a list of them. What
neither gives is the package's call contract.

## Decision

1. **One dispatch, in the core.** `call.tools.run_tool(tool, args, max_output_chars=, runtime=,
   on_call=)` runs the handler under `Tool.timeout_s`, turns a raise, a timeout or a wrong return
   type into an `is_error` `ToolOutput`, cuts an output over its budget in the middle
   (`context.cut_middle`), and calls the hook once with a `ToolRun`. It never raises. The
   pydantic-ai `Chat` adapter dispatches through it too, so its error texts are the same ones.
2. **Two thin projections, each behind an extra.** `adapters.mcp` (`[mcp]`) builds the SDK's
   `MCPServer` tools and `adapters.claude_agent_sdk` (`[agent-sdk]`) builds `SdkMcpTool`s. Each
   handler is `run_tool` plus the runtime's result shape: an MCP `CallToolResult` with `is_error`,
   or the Agent SDK's `{"content": [...], "is_error": ...}`. Neither adapter imports the other.
3. **The declared schema is what every client sees.** The MCP projection builds a keyword-only
   signature from the declared properties only so that the SDK's validation coerces each
   argument to its JSON type and refuses a missing required one. It then advertises the declared
   `parameters` verbatim, so `tools/list` matches what the `Chat` path sends. An optional argument
   sent as null is dropped, so the handler's own default applies. A property name Python cannot
   spell (`max-n`, `from`) is carried by a pydantic alias.
4. **The boundary marker is off by default on both projections.** The `Chat` adapter controls the
   provider wire and puts an untrusted output inside `<tool_output ... untrusted="true">`. An MCP
   client builds its own model context, and a client that parses the result text (JSON, say)
   would read the marker as content. `mark=True` opts in.
5. **Per-request access is a hook, not a subclass.** `adapters.mcp` takes `on_request(name,
   context)`, called per validated call with the SDK `Context` (the transport's request and its
   principal), for accounting that needs the caller. Neither hook can fail a call: a hook that
   raises is logged and the call proceeds.

## Consequences

- One declared list serves a model through `Chat`, an MCP client and the Agent SDK. The tools
  cannot drift apart between runtimes, and the call hook fires once per call on every runtime.
- A call the MCP server refuses before dispatch (an unknown name, arguments that fail validation)
  never reaches the handler or `on_call`; the SDK answers it as an error result naming the fields.
- Enums, bounds and formats in the schema are advertised, not enforced, on the MCP path, as on
  the `Chat` path: they stay the handler's to check.
- The Agent SDK wheel bundles its CLI binary, so `[agent-sdk]` stays out of `all`.

## Considered options

- **`MCPServer.add_tool(fn)` with the handler's own signature.** This needs a Python function per
  tool and advertises a schema derived from that function rather than the declared one. One
  declaration would no longer be the source for every runtime.
- **The MCP low-level `Server` with hand-written `list_tools` / `call_tool` handlers.** It takes a
  JSON Schema directly, but it gives up `MCPServer`'s argument validation, its context injection
  and composition with the SDK's own decorators on the same server.
- **A consumer-side registration loop per runtime.** That is the starting point this decision
  removes.
