"""The `Chat` port on the Claude Agent SDK's agent loop (`claude_agent_sdk.query`).

The SDK runs the model loop itself (it drives the Claude Code CLI). This module maps one
`ChatRequest` onto `ClaudeAgentOptions`, serves the request's tools as the SDK's in-process MCP
server (`sdk_server`, so every call dispatches through `call.tools.run_tool`), and maps the SDK's
messages onto the port's events: a streamed text or thinking delta is a `TextDelta` /
`ReasoningDelta`, a `ToolUseBlock` is a `ToolCallStarted`, its tool result a `ToolCallFinished`,
each model reply a `StepFinished`, and the `ResultMessage` the one `Finished`.

The call runs in its own task and hands events over a queue, so the call's deadline is scoped to
the call and not to whoever iterates the stream; closing the iterator cancels that task, which
stops the CLI.

The SDK keeps a conversation by session, not by history: the prompt is the request's last
message, which must be the user's, and an earlier message is not sent (a `CallWarning` says so).
`ChatRequest.settings` are `ClaudeAgentOptions` fields (`resume`, `effort`, ...) for this call;
the session the call ran in is `Generated.stamp["session_id"]`, the value to `resume` next time.

Invariants:
    - The model may call only the request's tools: the CLI's built-in tools are off (`tools=[]`),
      `allowed_tools` names the served tools only, `permission_mode` is `dontAsk`, and a
      `PreToolUse` hook denies any other name. `RESERVED` lists the options this adapter owns.
    - `stream` yields `Finished` exactly once, last, and never raises for a model, CLI or wire
      failure; `asyncio.CancelledError` from the caller propagates.
    - A run that ends without a `ResultMessage` (the CLI died mid-stream) is a failure, never
      `ok`; it is `in_stream` when output had started. The output so far stays in `messages`.
    - Reaching `max_steps` (the SDK's `max_turns`) is `truncated` / `provider_code="max_steps"`.
    - A failure's `reason` names the exception type, the CLI's exit code or the API status, never
      the CLI's stderr or a response body.
    - An untrusted tool output is sent inside the boundary marker (`mark=True`, the `Chat` path's
      rule); `ToolCallFinished.output` and the `tool_result` part hold it without the marker.
    - Usage and cost are the `ResultMessage`'s, summed by the SDK over the whole run; a
      `StepFinished` carries the step's own usage when the SDK reported it.

Rationale: ADR-0023, ADR-0033, ADR-0034.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import aclosing
from decimal import Decimal
from typing import Any

from llm_ports._extras import extra
from llm_ports.adapters._classify import kind_for_status
from llm_ports.adapters._pump import drained
from llm_ports.adapters.claude_agent_sdk._tools import allowed_names, sdk_server
from llm_ports.call.tools import ToolRun
from llm_ports.ports import (
    Answered,
    CallWarning,
    Chat,
    ChatRequest,
    Cost,
    Failure,
    FailureKind,
    Finish,
    Finished,
    Generated,
    Message,
    Part,
    ReasoningDelta,
    RetryMessage,
    StepFinished,
    StreamEvent,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    ToolOutput,
    Usage,
    Validator,
    failure,
)
from llm_ports.ports.outcomes import failure_reason

with extra("agent-sdk"):
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        CLIConnectionError,
        CLIJSONDecodeError,
        CLINotFoundError,
        HookMatcher,
        McpServerConfig,
        ProcessError,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )
    from claude_agent_sdk import StreamEvent as SdkStreamEvent
    from claude_agent_sdk import query as sdk_query

#: A function with `claude_agent_sdk.query`'s keywords (`prompt`, `options`), yielding SDK messages.
QueryFn = Callable[..., AsyncIterator[Any]]

#: The `ClaudeAgentOptions` fields the adapter sets from the request; `options` and `settings` may not.
RESERVED: frozenset[str] = frozenset(
    {
        "allowed_tools",
        "include_partial_messages",
        "max_turns",
        "mcp_servers",
        "model",
        "permission_mode",
        "system_prompt",
        "tools",
    }
)

_FIELDS = frozenset(f.name for f in dataclasses.fields(ClaudeAgentOptions))

#: `AssistantMessage.error`, by the failure kind each value is.
_ERROR_KINDS: Mapping[str, FailureKind] = {
    "authentication_failed": "auth",
    "billing_error": "quota",
    "rate_limit": "rate_limited",
    "invalid_request": "bad_request",
    "server_error": "server",
}

#: The API's `stop_reason`, by the unified finish.
_FINISH: Mapping[str, Any] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_call",
    "refusal": "content_filter",
}


def _cut_or_declined(raw: str | None, *, in_stream: bool) -> Failure | None:
    """Return the failure a successful result's `stop_reason` names, or None.

    A refusal, or a reply the token ceiling cut, is not `ok` (ADR-0034: every ending is a named
    outcome).
    """
    finish = _FINISH.get(raw or "")
    if finish == "content_filter":
        return failure(
            "refused", provider_code=raw, in_stream=in_stream, reason=f"the model declined (stop_reason={raw})"
        )
    if finish == "length":
        return failure(
            "truncated",
            provider_code=raw,
            in_stream=in_stream,
            reason=f"stop_reason={raw}: the token ceiling cut the reply",
        )
    return None


def _finish(raw: str | None) -> Finish | None:
    return None if raw is None else Finish(_FINISH.get(raw, "other"), raw)


def _count(usage: Mapping[str, Any], key: str) -> int | None:
    v = usage.get(key)
    return v if isinstance(v, int) else None


def _usage(usage: Mapping[str, Any] | None, requests: int = 1) -> Usage | None:
    """The API's usage dict as a `Usage`; `input` includes the cached tokens, as the port counts it."""
    if not usage:
        return None
    fresh, read, wrote = (
        _count(usage, k) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    )
    cached = (read or 0) + (wrote or 0)  # zero-ok: an absent cache bucket is none cached, not unknown input
    total = None if fresh is None else fresh + cached
    return Usage(
        input=total, output=_count(usage, "output_tokens"), cache_read=read, cache_write=wrote, requests=requests
    )


def _text(content: Any) -> str:
    """A tool result's content (a string or a list of content blocks) as text."""
    if isinstance(content, list):
        return "".join(str(c.get("text") or "") for c in content if isinstance(c, Mapping))
    return "" if content is None else str(content)


def _prompt(messages: Sequence[Message]) -> tuple[str | None, list[CallWarning]]:
    """The prompt (the last message's text, when it is the user's) and the warnings for what is not sent."""
    warns: list[CallWarning] = []
    if len(messages) > 1:
        detail = f"{len(messages) - 1} earlier messages not sent: the SDK keeps a conversation by session (resume)"
        warns.append(CallWarning("unsupported", "messages", detail))
    last = messages[-1] if messages else None
    if last is None or last.role != "user" or not last.text:
        return None, warns
    if any(p.kind != "text" for p in last.parts):
        warns.append(CallWarning("unsupported", "parts", "only the text parts of the user's message are sent"))
    return last.text, warns


def _classify(exc: Exception, *, in_stream: bool) -> Failure:
    """The failure a raised SDK error is; the reason names the type and exit code, never stderr."""
    name = type(exc).__name__
    if isinstance(exc, ProcessError):
        code = exc.exit_code
        return failure(
            "server", provider_code=f"exit_code={code}", in_stream=in_stream, reason=f"{name}: exit code {code}"
        )
    if isinstance(exc, CLINotFoundError):
        return failure("internal", reason=f"{name}: the Claude Code CLI is not installed")
    if isinstance(exc, CLIConnectionError):
        return failure("transport", in_stream=in_stream, reason=name)
    if isinstance(exc, CLIJSONDecodeError):
        return failure("malformed_response", in_stream=in_stream, reason=name)
    return failure("internal", in_stream=in_stream, reason=name)


class _Run:
    """One call's live state: the events handed out, the steps, the tool runs and the messages made."""

    def __init__(self, req: ChatRequest, server: str, put: Callable[[StreamEvent], None], now: float) -> None:
        self.req = req
        self._prefix = f"mcp__{server}__"
        self._put = put
        self._untrusted = {t.name: t.untrusted_output for t in req.tools}
        self.started = now
        self.emitted = False
        self.warnings: list[CallWarning] = []
        self.made: list[Message] = []
        self.runs: defaultdict[str, deque[ToolRun]] = defaultdict(deque)
        self.calls: dict[str, str] = {}
        self.steps = 0
        self.session_id: str | None = None
        self.model: str | None = None
        self.result: ResultMessage | None = None
        self.error: str | None = None
        self._open = False
        self._step_id: str | None = None
        self._parts: list[Part] = []
        self._results: list[Part] = []
        self._streamed = False
        self._thought = False
        self._step_usage: Mapping[str, Any] | None = None
        self._stop: str | None = None
        self.last_text = ""

    def emit(self, ev: StreamEvent) -> None:
        self.emitted = True
        self._put(ev)

    def on_call(self, run: ToolRun) -> None:
        """The `run_tool` hook: what each call did, matched to its result by tool name, in call order."""
        self.runs[run.tool].append(run)

    def message(self, msg: Any) -> None:
        """Fold one SDK message into the run."""
        if isinstance(msg, SdkStreamEvent):
            if msg.parent_tool_use_id is None:
                self._partial(msg.event)
        elif isinstance(msg, AssistantMessage):
            if msg.parent_tool_use_id is None:
                self._assistant(msg)
        elif isinstance(msg, UserMessage):
            self._tool_results(msg)
        elif isinstance(msg, SystemMessage):
            if msg.subtype == "init":
                self.session_id = msg.data.get("session_id") or self.session_id
        elif isinstance(msg, ResultMessage):
            self.close_step()
            self.result = msg
            self.session_id = msg.session_id or self.session_id

    def _begin(self, step_id: str | None) -> None:
        self.close_step()
        self.steps += 1
        self._open, self._step_id, self._streamed, self._thought = True, step_id, False, False
        self._stop, self._step_usage = None, None

    def _partial(self, event: Mapping[str, Any]) -> None:
        kind = event.get("type")
        if kind == "message_start":
            msg = event.get("message")
            self._begin(msg.get("id") if isinstance(msg, Mapping) else None)
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta" and delta.get("text"):
                self._streamed = True
                self.emit(TextDelta(str(delta["text"])))
            elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                self._thought = True
                self.emit(ReasoningDelta(str(delta["thinking"])))

    def _assistant(self, msg: AssistantMessage) -> None:
        changed = msg.message_id is not None and self._step_id is not None and msg.message_id != self._step_id
        if not self._open or self._results or changed:
            self._begin(msg.message_id)
        self._step_id = self._step_id or msg.message_id
        self.model = msg.model or self.model
        self.error = msg.error or self.error
        self._stop = msg.stop_reason or self._stop
        self._step_usage = msg.usage or self._step_usage
        for block in msg.content:
            if isinstance(block, TextBlock) and block.text:
                if not self._streamed:
                    self.emit(TextDelta(block.text))
                self._parts.append(Part("text", text=block.text))
            elif isinstance(block, ThinkingBlock) and block.thinking and not self._thought:
                self.emit(ReasoningDelta(block.thinking))
            elif isinstance(block, ToolUseBlock):
                name = block.name.removeprefix(self._prefix)
                self.calls[block.id] = name
                self._parts.append(Part("tool_call", call_id=block.id, name=name, args=dict(block.input)))
                self.emit(ToolCallStarted(block.id, name, dict(block.input)))

    def _tool_results(self, msg: UserMessage) -> None:
        blocks = msg.content if isinstance(msg.content, list) else []
        for block in blocks:
            if not isinstance(block, ToolResultBlock):
                continue
            name = self.calls.get(block.tool_use_id, "")
            queued = self.runs.get(name)
            if queued:
                run = queued.popleft()
                out, took, cut = run.output, run.duration_s, run.truncated
            else:  # refused before dispatch (a denied name): the SDK's own error text
                out, took, cut = ToolOutput(_text(block.content), is_error=bool(block.is_error)), 0.0, False
            self.emit(ToolCallFinished(block.tool_use_id, name, out, took, cut))
            untrusted = self._untrusted.get(name, True)
            self._results.append(
                Part("tool_result", text=out.content, call_id=block.tool_use_id, name=name, untrusted=untrusted)
            )

    def close_step(self) -> None:
        """End the open step: its assistant message, its tool results, and its `StepFinished`."""
        if not self._open:
            return
        if self._parts:
            self.made.append(Message("assistant", tuple(self._parts)))
            texts = [p.text or "" for p in self._parts if p.kind == "text"]
            self.last_text = "".join(texts) if texts else self.last_text
        if self._results:
            self.made.append(Message("tool", tuple(self._results)))
        stop = "tool_use" if self._results and self._stop is None else self._stop
        self.emit(StepFinished(self.steps, _finish(stop), _usage(self._step_usage)))
        self._open, self._parts, self._results = False, [], []

    def generated(self, got: Failure | None, value: Any = None) -> Generated[Any]:
        """The call's result: `value` on success, else `got` with what was made so far."""
        res = self.result
        usage = _usage(res.usage, requests=self.steps) if res is not None else None
        usd = res.total_cost_usd if res is not None else None
        cost = None if usd is None else Cost(Decimal(str(usd)), "provider", priced_model=self.req.model)
        return Generated(
            value=value if got is None else None,
            outcome="ok" if got is None else got.outcome,
            model=self.req.model,
            retries=0 if got is None else None,
            usage_v2=usage,
            cost=cost,
            finish=_finish(res.stop_reason if res is not None else None),
            answered=Answered(requested=self.req.model, model=self.model),
            warnings=tuple(self.warnings),
            failure=got,
            messages=tuple(self.made),
            steps=self.steps,
            stamp={"session_id": self.session_id},
        )

    def outcome(self) -> Failure | None:
        """The failure the `ResultMessage` reports, or one for a run that ended without it."""
        res = self.result
        if res is None:
            return failure("malformed_response", in_stream=self.emitted, reason="the agent run ended without a result")
        if res.subtype == "error_max_turns":
            return failure("truncated", provider_code="max_steps", reason=f"max_steps: {self.req.max_steps} turns")
        if not res.is_error:
            return _cut_or_declined(res.stop_reason, in_stream=self.emitted)
        status = res.api_error_status
        kind = kind_for_status(status) if status else _ERROR_KINDS.get(self.error or "", "server")
        detail = f"HTTP {status}" if status else (self.error or "error")
        return failure(
            kind, status=status, provider_code=res.subtype, in_stream=self.emitted, reason=f"{res.subtype}: {detail}"
        )


async def _deny_unserved(prefix: str, data: Mapping[str, Any]) -> dict[str, Any]:
    name = str(data.get("tool_name") or "")
    if name.startswith(prefix):
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": f"only the request's tools ({prefix}*) may be called",
        }
    }


class AgentSdkChat(Chat):
    """The `Chat` port over `claude_agent_sdk.query`; the module docstring states the contract.

    Args:
        server: The in-process MCP server's name; the model sees `mcp__<server>__<tool>`.
        options: `ClaudeAgentOptions` fields for every call (`cwd`, `setting_sources`, `env`,
            `hooks`, ...); a `PreToolUse` hook given here runs after the adapter's own.
        mark: Wrap an untrusted tool output in the boundary marker before the model sees it.
        query: Replaces `claude_agent_sdk.query` (a test's script).

    Raises:
        ValueError: `options` names a `RESERVED` field or one `ClaudeAgentOptions` does not have.
    """

    def __init__(
        self,
        *,
        server: str = "tools",
        options: Mapping[str, Any] | None = None,
        mark: bool = True,
        query: QueryFn | None = None,
    ) -> None:
        base = dict(options or {})
        bad = sorted((set(base) & RESERVED) | (set(base) - _FIELDS))
        if bad:
            raise ValueError(
                f"options may not set {', '.join(bad)}: reserved to the adapter or not a ClaudeAgentOptions field"
            )
        self._server = server
        self._base = base
        self._mark = mark
        self._query: QueryFn = query if query is not None else sdk_query

    async def stream[T](
        self,
        req: ChatRequest,
        output: type[T] = str,  # type: ignore[assignment]  # omitted, T is str; no TypeVar default spells it
        *,
        validate: Validator[T] | None = None,
        retry_message: RetryMessage | None = None,
    ) -> AsyncGenerator[StreamEvent]:
        """Run one call, yielding its events as they happen and `Finished` last, exactly once.

        `retry_message` is unused: the SDK runs no output re-ask. The result's `stamp` carries
        `session_id` (None when the CLI never reported one).

        Raises:
            asyncio.CancelledError: The consumer was cancelled; the call's task is cancelled first.
        """
        del retry_message
        queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
        task = asyncio.create_task(self._produce(req, output, validate, queue.put_nowait))
        async with aclosing(drained(queue, task, req.model)) as events:
            async for ev in events:
                yield ev

    def _options(self, req: ChatRequest, run: _Run) -> ClaudeAgentOptions:
        settings = dict(req.settings)
        for key in sorted(set(settings) & RESERVED | set(settings) - _FIELDS):
            run.warnings.append(CallWarning("unsupported", key, "not a per-call ClaudeAgentOptions field; dropped"))
            settings.pop(key)
        fields = {**self._base, **settings}
        prefix = f"mcp__{self._server}__"

        async def deny(data: Any, _tool_use_id: str | None, _context: Any) -> Any:
            return await _deny_unserved(prefix, data)

        hooks = dict(fields.pop("hooks", None) or {})
        hooks["PreToolUse"] = [HookMatcher(matcher=None, hooks=[deny]), *hooks.get("PreToolUse", [])]
        servers: dict[str, McpServerConfig] = {}
        if req.tools:
            servers[self._server] = sdk_server(
                self._server, req.tools, tool_output_chars=req.tool_output_chars, on_call=run.on_call, mark=self._mark
            )
        return ClaudeAgentOptions(
            **fields,
            system_prompt=req.system or None,
            model=req.model,
            mcp_servers=servers,
            tools=[],
            allowed_tools=allowed_names(self._server, req.tools),
            permission_mode="dontAsk",
            hooks=hooks,
            max_turns=req.max_steps,
            include_partial_messages=req.streamed,
        )

    async def _produce(
        self,
        req: ChatRequest,
        output: type[Any],
        validate: Callable[[Any], Sequence[Any]] | None,
        put: Callable[[StreamEvent], None],
    ) -> None:
        run = _Run(req, self._server, put, asyncio.get_running_loop().time())
        try:
            put(Finished(await self._converse(req, output, validate, run)))
        except Exception as exc:  # a bug in this adapter: reported as one, never a model outage
            put(Finished(run.generated(failure("internal", reason=failure_reason(exc)))))

    async def _converse(
        self,
        req: ChatRequest,
        output: type[Any],
        validate: Callable[[Any], Sequence[Any]] | None,
        run: _Run,
    ) -> Generated[Any]:
        if output is not str:
            return run.generated(failure("unsupported", reason="the agent SDK chat returns text; output must be str"))
        prompt, warns = _prompt(req.messages)
        run.warnings.extend(warns)
        if prompt is None:
            return run.generated(failure("bad_request", reason="the last message must be the user's, with text"))
        clocks = req.clocks.start(run.started)
        opts = self._options(req, run)
        try:
            async with asyncio.timeout_at(clocks.at):
                async for msg in self._query(prompt=prompt, options=opts):
                    run.message(msg)
        except TimeoutError:
            run.close_step()
            reason = f"the call ran past its {clocks.total_s:g} s deadline"
            return run.generated(failure("timeout", phase="total", in_stream=run.emitted, reason=reason))
        except Exception as exc:
            run.close_step()
            if run.result is None:  # an error result is followed by the CLI's exit; the result names it
                return run.generated(_classify(exc, in_stream=run.emitted))
        run.close_step()
        got = run.outcome()
        if got is not None:
            return run.generated(got)
        res = run.result
        value = res.result if res is not None and isinstance(res.result, str) else run.last_text
        try:
            problems = tuple(validate(value)) if validate is not None else ()
        except Exception as exc:  # a bug in the caller's validator is never a model outage
            return run.generated(failure("internal", reason=f"validator raised {type(exc).__name__}"))
        return dataclasses.replace(run.generated(None, value), problems=problems)


def session_lost(res: Generated[Any]) -> bool:
    """Whether a call told to `resume` a session failed because the CLI no longer has it. Pure.

    The CLI keeps a session in files beside it; without them it exits 1 before streaming anything,
    and that exit code is all it says. The same exit can have another cause, so this is a reason to
    run the turn once more without the session, which is how `call.conversation.converse` reads it.
    """
    f = res.failure
    return f is not None and f.provider_code == "exit_code=1" and not f.in_stream


__all__ = ["RESERVED", "AgentSdkChat", "QueryFn", "session_lost"]
