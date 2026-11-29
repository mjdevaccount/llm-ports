"""The tool doubles the runtime-projection tests share (`adapters.mcp`, `adapters.claude_agent_sdk`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from llm_ports.ports import Tool, ToolOutput


async def _echo(args: Mapping[str, Any]) -> ToolOutput:
    return ToolOutput(content=json.dumps(dict(args), sort_keys=True))


async def _raises(args: Mapping[str, Any]) -> ToolOutput:
    raise ValueError("no such key")


def echo(schema: Mapping[str, Any]) -> Tool:
    """A tool that answers with its arguments as sorted JSON."""
    return Tool("echo", "Echo the arguments.", schema, _echo)


def boom(schema: Mapping[str, Any]) -> Tool:
    """A tool whose handler always raises `ValueError("no such key")`."""
    return Tool("boom", "Always fails.", schema, _raises)
