"""`call.tools.run_tool`: the one dispatch every runtime shares."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

import pytest

from llm_ports.call.tools import ToolRun, distinct, mark_untrusted, run_tool, sent_text
from llm_ports.ports import Tool, ToolOutput

OBJ: dict[str, Any] = {"type": "object", "properties": {"q": {"type": "string"}}}


async def _echo(args: Mapping[str, Any]) -> ToolOutput:
    return ToolOutput(content=str(args.get("q", "")), meta={"seen": True})


async def _raises(args: Mapping[str, Any]) -> ToolOutput:
    raise KeyError("q")


async def _slow(args: Mapping[str, Any]) -> ToolOutput:
    await asyncio.sleep(5)
    return ToolOutput(content="late")


async def _wrong(args: Mapping[str, Any]) -> Any:
    return {"not": "a ToolOutput"}


async def test_a_call_reports_its_output_args_and_runtime() -> None:
    seen: list[ToolRun] = []
    run = await run_tool(Tool("echo", "Echo.", OBJ, _echo), {"q": "hi"}, runtime="mcp", on_call=seen.append)
    assert run.output == ToolOutput(content="hi", meta={"seen": True})
    assert run.args == {"q": "hi"} and run.runtime == "mcp" and run.tool == "echo"
    assert not run.truncated and run.chars_removed == 0 and run.duration_s >= 0
    assert seen == [run]


async def test_none_args_are_no_args() -> None:
    run = await run_tool(Tool("echo", "Echo.", OBJ, _echo), None)
    assert run.args == {} and run.output.content == ""


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (_raises, "KeyError: 'q'"),
        (_wrong, "TypeError: tool 't' returned dict, not ToolOutput"),
    ],
)
async def test_a_failing_handler_is_an_error_output_never_a_raise(handler: Any, expected: str) -> None:
    run = await run_tool(Tool("t", "T.", OBJ, handler), {})
    assert run.output.is_error and run.output.content == expected


async def test_a_handler_past_its_timeout_is_cancelled_and_reported() -> None:
    run = await run_tool(Tool("slow", "Slow.", OBJ, _slow, timeout_s=0.01), {})
    assert run.output.is_error and run.output.content == "TimeoutError: tool 'slow' ran past 0.01 s"


async def test_the_budget_cuts_the_middle_and_the_tool_budget_wins() -> None:
    long = Tool("echo", "Echo.", OBJ, _echo)
    run = await run_tool(long, {"q": "H" * 100 + "T" * 100}, max_output_chars=60)
    assert run.truncated and len(run.output.content) <= 60
    assert run.output.content.startswith("H") and run.output.content.endswith("T")
    assert "chars omitted]" in run.output.content and run.output.meta == {"seen": True}
    own = Tool("echo", "Echo.", OBJ, _echo, max_output_chars=50)
    assert len((await run_tool(own, {"q": "x" * 200}, max_output_chars=150)).output.content) <= 50
    assert not (await run_tool(long, {"q": "x" * 200})).truncated  # no budget: whole
    assert (await run_tool(long, {"q": "fits"}, max_output_chars=60)).output.content == "fits"


async def test_a_hook_that_raises_is_logged_and_the_result_stands(caplog: pytest.LogCaptureFixture) -> None:
    def hook(run: ToolRun) -> None:
        raise RuntimeError("ledger down")

    with caplog.at_level(logging.ERROR, logger="llm_ports.tools"):
        run = await run_tool(Tool("echo", "Echo.", OBJ, _echo), {"q": "ok"}, on_call=hook)
    assert run.output.content == "ok"
    assert "hook raised for 'echo'" in caplog.text


async def test_cancellation_propagates() -> None:
    task = asyncio.create_task(run_tool(Tool("slow", "Slow.", OBJ, _slow), {}))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_sent_text_marks_only_untrusted_tools_and_only_when_asked() -> None:
    untrusted = Tool("echo", "Echo.", OBJ, _echo)
    trusted = Tool("echo", "Echo.", OBJ, _echo, untrusted_output=False)
    run = await run_tool(untrusted, {"q": "<b>page</b>"})
    assert sent_text(untrusted, run, mark=False) == "<b>page</b>"
    assert sent_text(untrusted, run, mark=True) == mark_untrusted("echo", "<b>page</b>")
    assert sent_text(trusted, run, mark=True) == "<b>page</b>"
    assert mark_untrusted('a"b', "x") == '<tool_output name=\'a"b\' untrusted="true">\nx\n</tool_output>'


def test_distinct_keeps_order_and_refuses_a_shared_name() -> None:
    a, b = Tool("a", "A.", OBJ, _echo), Tool("b", "B.", OBJ, _echo)
    assert distinct(iter([b, a])) == (b, a)
    with pytest.raises(ValueError, match="two tools are named 'a'"):
        distinct([a, b, a])
