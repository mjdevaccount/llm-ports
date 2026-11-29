---
status: accepted
date: 2026-11-29
---

# A `Chat` over the Claude Agent SDK's loop: the SDK keeps the session, the adapter keeps the contract

## Context and problem statement

ADR-0033 projects a `Tool` list onto the Claude Agent SDK's in-process MCP server, but leaves
the run itself to the caller. A caller that drives `claude_agent_sdk.query` then writes the same
message mapping each time: partial stream events to text and thinking deltas, a `ToolUseBlock`
to a "tool started" event, a tool result to a "tool finished" event, the `ResultMessage` to usage
and cost. Each copy decides on its own what a run that ends without a result means. A CLI that
exits mid-stream, or a resume that names a lost session, then surfaces as a raised exception in
one copy and as a silent empty reply in another. Neither copy reaches the port's failure
vocabulary, so a trace or ledger downstream cannot tell a dead stream from an empty answer.

The SDK differs from the pydantic-ai `Chat` adapter in one structural way: it keeps the
conversation itself, by session (`resume`), and takes one prompt per run, not a message history.

## Decision

1. **`AgentSdkChat` implements `Chat` over `query`.** One `ChatRequest` becomes one
   `ClaudeAgentOptions`: `system` is the system prompt, `model` the model, `max_steps` the SDK's
   `max_turns`, `streamed` its `include_partial_messages`. The request's tools are served
   through ADR-0033's `sdk_server`, so the dispatch, the budget cut and the error shape are
   `run_tool`'s, and `ToolCallFinished` carries the `ToolRun` the call hook saw.
2. **The model may call only the request's tools.** The adapter owns the options that decide
   that (`RESERVED`): the CLI's built-in tools are off, `allowed_tools` names the served tools,
   `permission_mode` is `dontAsk`, and a `PreToolUse` hook denies any other name. A caller's
   `options` naming one of them is refused at construction; a `settings` key naming one is
   dropped with a `CallWarning`.
3. **The session is the SDK's; the port stays stateless.** The prompt is the last message, which
   must be the user's. Earlier messages are not sent and a `CallWarning` says so. `settings`
   are per-call `ClaudeAgentOptions` fields (`resume`, `effort`), and the run's session id is
   `Generated.stamp["session_id"]`. A caller that replays its own history renders it into the
   prompt.
4. **Every ending is a named outcome.** A `ResultMessage` with `error_max_turns` is `truncated` /
   `max_steps`; an error result is classified by its API status, then by the assistant message's
   error, then `server`. A raised SDK error maps by type: a CLI exit is `server` with
   `provider_code="exit_code=N"`, a missing CLI is `internal`, a broken connection is `transport`,
   undecodable output is `malformed_response`. A run that ends with no `ResultMessage` is
   `malformed_response`, `in_stream` when output had started. The deadline is `timeout` /
   `total`. No reason carries the CLI's stderr.
5. **The run has its own task**, as in the pydantic-ai adapter. The deadline is scoped to the call,
   and closing the stream cancels the task, which stops the CLI in the task that started it.
6. **Untrusted output is marked on this path.** Like the pydantic-ai `Chat`, and unlike the bare
   projection (ADR-0033, 4), the adapter sends an untrusted tool output inside the boundary marker,
   because the model is the reader here. The events and messages hold the output unmarked.

## Consequences

- One consumer loop serves the SDK and every other `Chat`: the same events and the same
  `Finished`.
- A dead stream, a lost resume and a refused call are distinguishable by `failure.kind`,
  `provider_code` and `in_stream`. A caller's fallback, such as retrying fresh when a resume
  failed before any output, reads those fields and no exception text.
- Tool durations and truncation are matched to tool results by tool name, in call order. The
  SDK's handler is not given the tool-use id, so two parallel calls of one tool that finish out of
  order can swap their durations and outputs in the events; what the model saw is unaffected.
- `check_chat` passes against a scripted `query` with partial messages on and off.

## Considered options

- **`ClaudeSDKClient` (the bidirectional client).** It keeps a live CLI process across turns,
  which a stateless port call has no lifetime for. `query` with `resume` gives the same
  continuity per call.
- **Render the history into the prompt in the adapter.** This duplicates what the SDK's session
  already holds whenever `resume` is used, and loses tool-call structure. It stays the
  caller's choice, made explicit by the warning.
- **Leave the mapping to each caller.** That is the starting point this decision removes.
