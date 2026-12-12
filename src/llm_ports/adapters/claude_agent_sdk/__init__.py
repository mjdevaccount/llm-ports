"""The Claude Agent SDK (extra `[agent-sdk]`): one `Tool` list as its in-process tools, and a `Chat`.

Two halves, each usable alone:

- `sdk_tools` / `sdk_server` / `allowed_names` project a list of `ports.Tool` onto the SDK's
  in-process MCP server, for a caller that builds its own `ClaudeAgentOptions` (ADR-0033).
- `AgentSdkChat` is the `Chat` port over the SDK's agent loop (`claude_agent_sdk.query`): the
  request's tools are served through the same projection, and the SDK's messages become the
  port's stream events, ending in exactly one `Finished` (ADR-0034). `session_lost` recognises a
  resume of a session the CLI no longer has (ADR-0090).

Example:
    ```{.python test="skip"}
    chat = AgentSdkChat(server="tools", options={"cwd": "/tmp/agent", "setting_sources": []})
    async for ev in chat.stream(ChatRequest(model="claude-x", messages=(user,), tools=TOOLS)):
        ...
    ```

Rationale: ADR-0033, ADR-0034.
"""

from llm_ports.adapters.claude_agent_sdk._chat import RESERVED, AgentSdkChat, QueryFn, session_lost
from llm_ports.adapters.claude_agent_sdk._tools import allowed_names, sdk_server, sdk_tools

__all__ = ["RESERVED", "AgentSdkChat", "QueryFn", "allowed_names", "sdk_server", "sdk_tools", "session_lost"]
