"""`call.roster`: one declaration, every call reported once, a failed function is an answer."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest

from llm_ports.call.roster import Roster, RosterCall, ToolSpec, UnknownTool, error_of
from llm_ports.call.tools import run_tool


async def look_up(key: str) -> dict[str, Any]:
    return {"key": key}


async def broken() -> dict[str, Any]:
    raise KeyError("gone")


async def slow() -> None:
    await asyncio.sleep(30)


KEY = {"key": {"type": "string"}}


def _roster(**kw: Any) -> tuple[Roster, list[RosterCall]]:
    seen: list[RosterCall] = []
    specs = [
        ToolSpec(look_up, "Look a key up.", KEY, ("key",)),
        ToolSpec(broken, "Breaks.", {}),
        ToolSpec(slow, "Slow.", {}, timeout_s=0.01),
    ]
    return Roster("demo", specs, timeout_s=5.0, on_call=seen.append, **kw), seen


async def test_a_call_returns_the_functions_answer_and_is_reported_once() -> None:
    roster, seen = _roster()
    assert await roster.call("look_up", {"key": "a"}, via="http") == {"key": "a"}
    (c,) = seen
    assert (c.roster, c.tool, c.ok, c.error, c.via) == ("demo", "look_up", True, None, "http")
    assert c.duration_s >= 0


async def test_an_unknown_name_is_its_own_error_and_reported() -> None:
    roster, seen = _roster()
    with pytest.raises(UnknownTool):
        await roster.call("nope")
    assert [(c.tool, c.ok, c.error) for c in seen] == [("nope", False, "unknown tool")]
    text, is_error = await roster.answer("nope")
    assert is_error and json.loads(text) == {"error": "unknown tool: nope"}


async def test_a_function_that_raises_key_error_is_a_failure_not_an_unknown_tool() -> None:
    roster, seen = _roster()
    text, is_error = await roster.answer("broken")
    assert is_error and "KeyError" in json.loads(text)["error"]
    assert seen[0].error is not None and seen[0].error.startswith("KeyError")


async def test_a_timed_out_call_is_reported_though_it_returned_nothing() -> None:
    roster, seen = _roster()
    (tool,) = [t for t in roster.tools(via="chat") if t.name == "slow"]
    run = await run_tool(tool, {})
    assert run.output.is_error and "ran past" in run.output.content
    assert [(c.tool, c.ok, c.via) for c in seen] == [("slow", False, "chat")]
    assert seen[0].error is not None and seen[0].error.startswith("CancelledError")


def test_tools_keep_order_schema_and_each_ones_timeout_and_drop_the_withheld() -> None:
    roster, _ = _roster()
    tools = roster.tools(withheld={"broken"})
    assert [(t.name, t.timeout_s) for t in tools] == [("look_up", 5.0), ("slow", 0.01)]
    assert tools[0].parameters == {"type": "object", "properties": KEY, "required": ["key"]}
    assert all(t.untrusted_output for t in tools)
    assert roster.specs[0].function_schema["function"]["name"] == "look_up"


async def test_replacing_a_function_reaches_the_served_tools() -> None:
    roster, _ = _roster()
    (tool, *_) = roster.tools()

    async def other(key: str) -> str:
        return key.upper()

    roster.fns["look_up"] = other
    assert (await tool.handler({"key": "a"})).content == '"A"'


async def test_the_note_names_an_error_the_function_answered_instead_of_raising() -> None:
    assert error_of({"error": "x" * 500}) == "x" * 120
    assert error_of({"error": ""}) is None and error_of([1]) is None
    roster, seen = _roster(note=lambda out: f"saw {out['key']}")
    await roster.call("look_up", {"key": "a"})
    assert (seen[0].ok, seen[0].error) == (True, "saw a")


async def test_a_hook_or_a_note_that_raises_is_logged_and_the_answer_stands(caplog: pytest.LogCaptureFixture) -> None:
    def boom(_: Any) -> None:
        raise RuntimeError("sink down")

    roster = Roster("demo", [ToolSpec(look_up, "d", KEY)], on_call=boom, note=boom)
    with caplog.at_level(logging.WARNING, logger="llm_ports.roster"):
        assert await roster.call("look_up", {"key": "a"}) == {"key": "a"}
    assert [("note" in r.getMessage(), "on_call" in r.getMessage()) for r in caplog.records] == [
        (True, False),
        (False, True),
    ]


def test_a_name_declared_twice_or_missing_is_refused() -> None:
    with pytest.raises(ValueError, match="look_up"):
        Roster("demo", [ToolSpec(look_up, "a", KEY), ToolSpec(look_up, "b", KEY)])

    class Nameless:
        async def __call__(self) -> None: ...

    with pytest.raises(ValueError, match="needs a name"):
        ToolSpec(Nameless(), "d", {})
    assert ToolSpec(Nameless(), "d", {}, name="given").name == "given"
