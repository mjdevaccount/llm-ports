"""`AgentSdkChat`: the `Chat` port over the Claude Agent SDK's `query`, driven by a scripted `query`.

The script plays `testing.Turn`s the way the SDK reports a run (system init, partial stream events,
assistant messages, tool results, one result message). Each tool call runs through the SDK
in-process server the adapter built, over a real MCP client session, so the dispatch is the
adapter's own and the CLI binary the SDK bundles is never started.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import mcp
import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    CLIConnectionError,
    CLIJSONDecodeError,
    CLINotFoundError,
    ProcessError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from llm_ports.adapters.claude_agent_sdk import RESERVED, AgentSdkChat, session_lost
from llm_ports.ports import (
    ChatRequest,
    Finished,
    Generated,
    Message,
    Part,
    ReasoningDelta,
    StepFinished,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    failure,
)
from llm_ports.testing import conformance as cf
from llm_ports.testing._chat import Turn
from tests.adapters._tools import echo

SERVER = "t"
STATUS = {"bad_request": 400, "rate_limited": 429, "overloaded": 529}
ECHO = echo({"type": "object", "properties": {"q": {"type": "string"}}})


def _result(**kw: Any) -> ResultMessage:
    base: dict[str, Any] = {
        "subtype": "success",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "session_id": "s-1",
    }
    return ResultMessage(**{**base, **kw})


def _stream(event: dict[str, Any]) -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s-1", event=event)


def scripted(script: Sequence[Turn], seen: list[ClaudeAgentOptions] | None = None) -> Any:
    """A `query` that plays `script`, one turn per model request, running tools through the server."""

    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        assert prompt
        if seen is not None:
            seen.append(options)
        yield SystemMessage("init", {"session_id": "s-1"})
        server: Any = options.mcp_servers
        for n, turn in enumerate(script, start=1):
            if turn.failed is not None:
                status = STATUS.get(turn.failed.kind)
                yield _result(is_error=True, api_error_status=status, num_turns=n)
                return
            mid = f"m{n}"
            if options.include_partial_messages:
                yield _stream({"type": "message_start", "message": {"id": mid}})
                if turn.reasoning:
                    yield _stream(
                        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": turn.reasoning}}
                    )
                if turn.text:
                    yield _stream({"type": "content_block_delta", "delta": {"type": "text_delta", "text": turn.text}})
            blocks: list[Any] = [ThinkingBlock(turn.reasoning, "sig")] if turn.reasoning else []
            blocks += [TextBlock(turn.text)] if turn.text else []
            ids = [c.call_id or f"c{n}{i}" for i, c in enumerate(turn.calls)]
            blocks += [
                ToolUseBlock(i, f"mcp__{SERVER}__{c.name}", dict(c.args)) for i, c in zip(ids, turn.calls, strict=True)
            ]
            stop = "tool_use" if turn.calls else "end_turn"
            usage = {"input_tokens": 3, "output_tokens": 2}
            yield AssistantMessage(blocks, "claude-x", usage=usage, message_id=mid, stop_reason=stop)
            if not turn.calls:
                yield _result(
                    result=turn.text,
                    num_turns=n,
                    usage={"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 5},
                    total_cost_usd=0.25,
                    stop_reason="end_turn",
                )
                return
            async with mcp.Client(server[SERVER]["instance"]) as client:
                for cid, c in zip(ids, turn.calls, strict=True):
                    res = await client.call_tool(c.name, dict(c.args))
                    text = res.content[0].text  # type: ignore[union-attr]  # the projection sends one text block
                    yield UserMessage([ToolResultBlock(cid, [{"type": "text", "text": text}], res.is_error)])
            if n >= options.max_turns:  # type: ignore[operator]  # the adapter always sets it
                yield _result(subtype="error_max_turns", is_error=True, num_turns=n)
                return

    return query


def _req(*msgs: Message, **kw: Any) -> ChatRequest:
    user = (Message("user", (Part("text", text="hi"),)),)
    return ChatRequest(model="claude-x", messages=msgs or user, **kw)


async def _events(chat: AgentSdkChat, req: ChatRequest) -> tuple[list[Any], Generated[Any]]:
    events = [ev async for ev in chat.stream(req)]
    last = events[-1]
    assert isinstance(last, Finished)
    return events, last.result


async def test_check_chat_passes() -> None:
    cases = await cf.check_chat(lambda s: AgentSdkChat(server=SERVER, query=scripted(s)))
    assert "max_steps_truncated" in cases and "close_stops" in cases


async def test_check_chat_passes_without_partial_messages() -> None:
    """A model that cannot stream: the whole blocks become the deltas, once each."""

    def make(s: Sequence[Turn]) -> Any:
        chat = AgentSdkChat(server=SERVER, query=scripted(s))
        real = chat.stream

        def unstreamed(req: ChatRequest, *a: Any, **k: Any) -> Any:
            return real(ChatRequest(**{**_fields(req), "streamed": False}), *a, **k)

        chat.stream = unstreamed  # type: ignore[method-assign]  # the request rewritten, the adapter unchanged
        return chat

    assert await cf.check_chat(make)


def _fields(req: ChatRequest) -> dict[str, Any]:
    return {f: getattr(req, f) for f in req.__dataclass_fields__}


async def test_the_options_hold_the_request_and_only_its_tools() -> None:
    seen: list[ClaudeAgentOptions] = []
    chat = AgentSdkChat(server=SERVER, options={"cwd": "/tmp/x"}, query=scripted([Turn.reply("ok")], seen))
    req = _req(system="be terse", tools=(ECHO,), max_steps=3, settings={"resume": "s-0"})
    _, res = await _events(chat, req)
    opts = seen[0]
    assert (opts.system_prompt, opts.model, opts.max_turns, opts.resume, opts.cwd) == (
        "be terse",
        "claude-x",
        3,
        "s-0",
        "/tmp/x",
    )
    assert opts.tools == [] and opts.permission_mode == "dontAsk"
    assert opts.allowed_tools == [f"mcp__{SERVER}__echo"] and set(opts.mcp_servers) == {SERVER}  # type: ignore[arg-type]
    assert res.outcome == "ok" and res.stamp["session_id"] == "s-1" and res.warnings == ()


async def test_the_hook_denies_any_tool_it_does_not_serve_and_keeps_the_callers_hooks() -> None:
    seen: list[ClaudeAgentOptions] = []
    mine = object()
    chat = AgentSdkChat(
        server=SERVER,
        options={"hooks": {"PreToolUse": [mine], "Stop": [mine]}},
        query=scripted([Turn.reply("ok")], seen),
    )
    await _events(chat, _req(tools=(ECHO,)))
    hooks: Any = seen[0].hooks
    assert hooks["PreToolUse"][1] is mine and hooks["Stop"] == [mine]
    deny = hooks["PreToolUse"][0].hooks[0]
    assert await deny({"tool_name": f"mcp__{SERVER}__echo"}, None, None) == {}
    refused = await deny({"tool_name": "Bash"}, None, None)
    assert refused["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_options_that_the_adapter_owns_or_the_sdk_lacks_are_refused() -> None:
    for key in (*sorted(RESERVED), "no_such_field"):
        with pytest.raises(ValueError, match=key):
            AgentSdkChat(options={key: 1})


async def test_unsupported_settings_and_earlier_messages_are_warned_not_sent() -> None:
    seen: list[ClaudeAgentOptions] = []
    chat = AgentSdkChat(server=SERVER, query=scripted([Turn.reply("ok")], seen))
    earlier = Message("assistant", (Part("text", text="before"),))
    user = Message("user", (Part("text", text="now"), Part("image", data=b"x", media_type="image/png")))
    _, res = await _events(chat, _req(earlier, user, settings={"model": "other", "temperature": 0.1}))
    assert {w.setting for w in res.warnings} == {"model", "temperature", "messages", "parts"}
    assert seen[0].model == "claude-x" and res.outcome == "ok"


async def test_the_result_carries_usage_cost_steps_and_the_streamed_reasoning() -> None:
    chat = AgentSdkChat(
        server=SERVER, query=scripted([Turn.tool("echo", {"q": "a"}), Turn.reply("done", reasoning="hmm")])
    )
    events, res = await _events(chat, _req(tools=(ECHO,)))
    assert [e.text for e in events if isinstance(e, ReasoningDelta)] == ["hmm"]
    steps = [e for e in events if isinstance(e, StepFinished)]
    assert [(s.n, s.finish.unified if s.finish else None) for s in steps] == [(1, "tool_call"), (2, "stop")]
    assert steps[0].usage is not None and steps[0].usage.input == 3
    assert res.usage_v2 is not None and (res.usage_v2.input, res.usage_v2.cache_read, res.usage_v2.output) == (15, 5, 4)
    assert res.cost is not None and str(res.cost.usd) == "0.25" and res.cost.source == "provider"
    assert res.steps == 2 and res.answered is not None and res.answered.model == "claude-x"
    started = next(e for e in events if isinstance(e, ToolCallStarted))
    finished = next(e for e in events if isinstance(e, ToolCallFinished))
    assert started.name == finished.name == "echo" and started.call_id == finished.call_id


async def test_an_untrusted_output_is_marked_for_the_model_and_bare_in_the_events() -> None:
    sent: list[str] = []
    base = scripted([Turn.tool("echo", {"q": "a"}), Turn.reply("ok")])

    async def recorder(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        async for msg in base(prompt=prompt, options=options):
            if isinstance(msg, UserMessage):
                sent.append(msg.content[0].content[0]["text"])  # type: ignore[index,union-attr]  # the script's shape
            yield msg

    events, _ = await _events(AgentSdkChat(server=SERVER, query=recorder), _req(tools=(ECHO,)))
    finished = next(e for e in events if isinstance(e, ToolCallFinished))
    assert sent[0].startswith("<tool_output") and not finished.output.content.startswith("<tool_output")


async def test_a_result_for_a_call_never_dispatched_keeps_the_sdks_text() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield AssistantMessage([ToolUseBlock("c1", "Bash", {})], "claude-x", stop_reason="tool_use")
        yield UserMessage([TextBlock("ignored"), ToolResultBlock("c1", "denied", True)])
        yield AssistantMessage([TextBlock("ok")], "claude-x", stop_reason="end_turn")
        yield _result(result="ok")

    events, res = await _events(AgentSdkChat(query=query), _req())
    finished = next(e for e in events if isinstance(e, ToolCallFinished))
    assert finished.output.content == "denied" and finished.output.is_error and finished.duration_s == 0.0
    assert res.outcome == "ok" and res.steps == 2


async def test_a_run_that_dies_mid_stream_is_an_in_stream_failure_with_its_output() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield AssistantMessage([TextBlock("half")], "claude-x")

    _, res = await _events(AgentSdkChat(query=query), _req())
    assert res.outcome == "unavailable" and res.failure is not None
    assert res.failure.kind == "malformed_response" and res.failure.in_stream
    assert res.messages[0].text == "half"


@pytest.mark.parametrize(
    ("exc", "kind", "code"),
    [
        (ProcessError("Command failed", exit_code=1, stderr="SECRET stderr"), "server", "exit_code=1"),
        (CLINotFoundError(), "internal", None),
        (CLIConnectionError("gone"), "transport", None),
        (CLIJSONDecodeError("{bad", ValueError("x")), "malformed_response", None),
        (RuntimeError("other"), "internal", None),
    ],
)
async def test_a_raised_sdk_error_is_a_named_failure_without_stderr(
    exc: Exception, kind: str, code: str | None
) -> None:
    class Raises:
        """An SDK message stream whose first pull raises `exc`."""

        def __aiter__(self) -> Raises:
            return self

        async def __anext__(self) -> Any:
            raise exc

    def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        return Raises()

    _, res = await _events(AgentSdkChat(query=query), _req())
    assert res.failure is not None and res.failure.kind == kind and res.failure.provider_code == code
    assert "SECRET" not in res.failure.reason and not res.failure.in_stream


async def test_an_error_result_followed_by_the_cli_exit_is_named_by_the_result() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield AssistantMessage([TextBlock("")], "claude-x", error="rate_limit")
        yield _result(is_error=True)
        raise ProcessError("Command failed", exit_code=1)

    _, res = await _events(AgentSdkChat(query=query), _req())
    assert res.failure is not None and res.failure.kind == "rate_limited" and res.failure.provider_code == "success"


async def test_the_deadline_ends_the_run_as_a_timeout() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield _stream({"type": "message_start", "message": {"id": "m1"}})
        yield _stream({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "slow"}})
        await asyncio.sleep(5)

    _, res = await _events(AgentSdkChat(query=query), _req(timeout_s=0.05))
    assert res.failure is not None and res.failure.kind == "timeout" and res.failure.phase == "total"
    assert res.failure.in_stream


async def test_output_other_than_text_and_a_prompt_that_is_not_the_users_are_request_faults() -> None:
    chat = AgentSdkChat(query=scripted([]))
    res = await chat.chat(_req(), dict)
    assert res.failure is not None and res.failure.kind == "unsupported"
    res = await chat.chat(_req(Message("assistant", (Part("text", text="x"),))))
    assert res.failure is not None and res.failure.kind == "bad_request"


async def test_the_validator_sees_the_value_and_a_raising_one_is_internal() -> None:
    def picky(value: str) -> Sequence[str]:
        return ["too short"] if len(value) < 5 else []

    res = await AgentSdkChat(query=scripted([Turn.reply("ok")])).chat(_req(), validate=picky)
    assert res.outcome == "ok" and res.problems == ("too short",)

    def broken(value: str) -> Sequence[str]:
        raise KeyError(value)

    res = await AgentSdkChat(query=scripted([Turn.reply("ok")])).chat(_req(), validate=broken)
    assert res.failure is not None and res.failure.kind == "internal"


async def test_a_bug_in_the_mapping_is_an_internal_failure_never_a_hang() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield SystemMessage("init", {})
        yield StreamEvent(uuid="u", session_id="s", event={"type": "content_block_delta", "delta": None})  # type: ignore[dict-item]
        yield _result(result="fine")

    events, res = await _events(AgentSdkChat(query=query), _req())
    assert res.outcome == "ok" and res.value == "fine" and res.stamp["session_id"] == "s-1"
    assert not [e for e in events if isinstance(e, TextDelta)]

    def bad_settings(req: ChatRequest) -> Mapping[str, Any]:
        raise RuntimeError("bug")

    chat = AgentSdkChat(query=scripted([Turn.reply("ok")]))
    chat._options = lambda req, run: bad_settings(req)  # type: ignore[method-assign,assignment,return-value]  # a planted bug
    res = await chat.chat(_req())
    assert res.failure is not None and res.failure.kind == "internal"


async def test_a_sub_agents_messages_and_other_system_frames_are_not_the_reply() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield SystemMessage("status", {"session_id": "other"})
        yield StreamEvent(uuid="u", session_id="s", event={"type": "message_start"}, parent_tool_use_id="p")
        yield AssistantMessage([TextBlock("inner")], "claude-x", parent_tool_use_id="p")
        yield _stream({"type": "message_start"})
        yield _stream({"type": "message_delta"})
        yield AssistantMessage([TextBlock("outer")], "claude-x", stop_reason="pause_turn")
        yield UserMessage("plain text, no tool results")
        yield _result(result="outer")

    events, res = await _events(AgentSdkChat(query=query), _req())
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "outer"
    assert res.value == "outer" and res.steps == 1 and res.stamp["session_id"] == "s-1"
    step = next(e for e in events if isinstance(e, StepFinished))
    assert step.finish is not None and step.finish.unified == "other" and step.usage is None


@pytest.mark.parametrize(
    ("stop", "outcome", "kind"),
    [("max_tokens", "truncated", "truncated"), ("refusal", "refused", "refused")],
)
async def test_a_successful_result_that_was_cut_or_declined_is_not_ok(stop: str, outcome: str, kind: str) -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield AssistantMessage([TextBlock("half a rep")], "claude-x", stop_reason=stop)
        yield _result(result="half a rep", stop_reason=stop)

    _, res = await _events(AgentSdkChat(query=query), _req())
    assert res.outcome == outcome and res.value is None and res.failure is not None
    assert (res.failure.kind, res.failure.provider_code) == (kind, stop)
    assert res.messages and res.messages[-1].parts[0].text == "half a rep"


async def test_a_successful_result_that_ended_its_turn_is_ok() -> None:
    async def query(*, prompt: str, options: ClaudeAgentOptions) -> AsyncIterator[Any]:
        yield AssistantMessage([TextBlock("done")], "claude-x", stop_reason="end_turn")
        yield _result(result="done", stop_reason="end_turn")

    _, res = await _events(AgentSdkChat(query=query), _req())
    assert res.outcome == "ok" and res.value == "done"


def test_session_lost_reads_only_the_exit_a_resume_gives_before_any_output() -> None:
    def ended(kind: Any, **kw: Any) -> Generated[Any]:
        f = failure(kind, **kw)
        return Generated(value=None, outcome=f.outcome, failure=f)

    assert session_lost(ended("server", provider_code="exit_code=1"))
    assert not session_lost(ended("server", provider_code="exit_code=1", in_stream=True))
    assert not session_lost(ended("server", provider_code="exit_code=2"))
    assert not session_lost(ended("transport"))
    assert not session_lost(Generated(value="ok", outcome="ok"))
