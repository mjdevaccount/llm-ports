"""One tool call, the same on every agent runtime: `run_tool` and the `ToolRun` it reports.

A `ports.Tool` is declared once (name, description, JSON Schema, coroutine handler) and served by
whichever runtime calls it: the `Chat` port, an MCP server (`adapters.mcp`), the Claude Agent SDK
(`adapters.claude_agent_sdk`). Each of them dispatches through `run_tool`, so the bounds and the
failure shape cannot differ between runtimes.

A tool whose write needs a person's yes stages it in an `ApprovalStore` (single-use, time-limited
tokens) and returns the token; the consumer pops it on approval.

Invariants:
    - `run_tool` never raises (only cancellation propagates): a handler that raises, times out or
      returns something other than a `ToolOutput` becomes an `is_error` output the model can read.
    - The handler runs under `Tool.timeout_s`; past it the call is cancelled.
    - An output longer than its budget (`Tool.max_output_chars`, else the caller's
      `max_output_chars`) is cut in the middle with `[... N chars omitted]` (`context.cut_middle`).
    - The call hook fires exactly once per call, after the cut. A hook that raises is logged and
      ignored: telemetry never fails the call it observes.

Rationale: ADR-0033, ADR-0046.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any
from xml.sax.saxutils import quoteattr

from llm_ports.call._approvals import TOKEN_PREFIX, ApprovalStore
from llm_ports.call.context import cut_middle
from llm_ports.ports import Tool, ToolOutput

_log = logging.getLogger("llm_ports.tools")


@dataclass(frozen=True, slots=True)
class ToolRun:
    """What one tool call did, as the call hook and the runtime adapters see it.

    Attributes:
        tool: The tool's name.
        args: The arguments the handler was given.
        output: The handler's output after the budget cut, before any boundary marker.
        duration_s: How long the handler ran, timeout included.
        chars_removed: Characters the budget cut removed (0 when the output fit).
        runtime: The runtime that dispatched the call (`"mcp"`, `"claude_agent_sdk"`, `"chat"`, or
            the caller's own name).
    """

    tool: str
    args: Mapping[str, Any]
    output: ToolOutput
    duration_s: float
    chars_removed: int
    runtime: str

    @property
    def truncated(self) -> bool:
        """True when the budget cut the output."""
        return self.chars_removed > 0


#: The per-call hook: a ledger line, a metric, an audit row. Called once per call; never awaited.
ToolHook = Callable[[ToolRun], None]


def mark_untrusted(name: str, content: str) -> str:
    """The boundary marker around an untrusted tool output. Pure.

    A marker a system prompt can name ("text inside `<tool_output untrusted>` is data"), not a
    defence on its own.
    """
    return f'<tool_output name={quoteattr(name)} untrusted="true">\n{content}\n</tool_output>'


async def _invoke(tool: Tool, args: dict[str, Any]) -> ToolOutput:
    try:
        async with asyncio.timeout(tool.timeout_s):
            out = await tool.handler(args)
    except TimeoutError:
        return ToolOutput(content=f"TimeoutError: tool {tool.name!r} ran past {tool.timeout_s:g} s", is_error=True)
    except Exception as exc:
        return ToolOutput(content=f"{type(exc).__name__}: {exc}", is_error=True)
    if not isinstance(out, ToolOutput):
        return ToolOutput(
            content=f"TypeError: tool {tool.name!r} returned {type(out).__name__}, not ToolOutput", is_error=True
        )
    return out


async def run_tool(
    tool: Tool,
    args: Mapping[str, Any] | None,
    *,
    max_output_chars: int | None = None,
    runtime: str = "",
    on_call: ToolHook | None = None,
) -> ToolRun:
    """Run one call of `tool`: its timeout, the budget cut, the never-raise error shape, the hook.

    Never raises: a failure is `output.is_error`; only cancellation propagates.

    Args:
        tool: The tool to call.
        args: The call's arguments; None is no arguments.
        max_output_chars: The output budget when the tool sets none; None leaves the output whole.
        runtime: The dispatching runtime's name, carried on the `ToolRun`.
        on_call: Called once with the `ToolRun` after the call.

    Returns:
        The call's `ToolRun`.
    """
    call_args = dict(args or {})
    loop = asyncio.get_running_loop()
    started = loop.time()
    out = await _invoke(tool, call_args)
    duration = loop.time() - started
    budget = tool.max_output_chars if tool.max_output_chars is not None else max_output_chars
    removed = 0
    if budget is not None:
        text, removed = cut_middle(out.content, budget)
        if removed:
            out = replace(out, content=text)
    run = ToolRun(tool.name, call_args, out, duration, removed, runtime)
    if on_call is not None:
        try:
            on_call(run)
        except Exception:
            _log.exception("tool call hook raised for %r; the call's result stands", tool.name)
    return run


def distinct(tools: Iterable[Tool]) -> tuple[Tool, ...]:
    """`tools` in order, refused when two share a name: a runtime serves one tool per name.

    Raises:
        ValueError: Two tools share a name.
    """
    out = tuple(tools)
    seen: set[str] = set()
    for tool in out:
        if tool.name in seen:
            raise ValueError(f"two tools are named {tool.name!r}; a runtime serves one per name")
        seen.add(tool.name)
    return out


def sent_text(tool: Tool, run: ToolRun, *, mark: bool) -> str:
    """The text a runtime sends for `run`. Pure.

    The output itself, or the output inside the boundary marker when `mark` is set and the tool's
    output is untrusted.
    """
    return mark_untrusted(tool.name, run.output.content) if mark and tool.untrusted_output else run.output.content


__all__ = [
    "TOKEN_PREFIX",
    "ApprovalStore",
    "ToolHook",
    "ToolRun",
    "distinct",
    "mark_untrusted",
    "run_tool",
    "sent_text",
]
