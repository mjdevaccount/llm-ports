---
status: accepted
date: 2026-12-01
---

# Conversation history and tool approvals are bounded, in-process, and never raise

## Context and problem statement

Two chat-agent mechanisms recur in every consumer that runs a tool-using assistant:

- A model endpoint that keeps no conversation state needs prior turns resent. The server can keep
  a ring per session, which dies with the process; or the client, which already holds the
  transcript, can send it back. Replayed text is operator-supplied input headed for a prompt: an
  unbounded or unchecked replay can inject a `system` turn, blow the request size, or fail the
  request on a malformed store.
- A tool that proposes a write a person must approve needs somewhere to hold the proposal between
  the request that proposed it and the request that approves it. Agent runtimes offer a
  pause-and-resume approval inside ONE run; that does not cover a token that crosses requests or
  a model runtime the library does not drive.

## Decision drivers

- A malformed replay degrades to "no memory", never to a failed request.
- Replayed text is data: whitelisted roles, delimited, bounded per message, per turn count and in
  total; the oldest goes first.
- The in-process record outranks a replay, so a stale client cannot rewrite a live thread.
- A proposal pops at most once and lapses after a TTL; its staging is logged so a lapsed proposal
  can be reconstructed, with only a token prefix in the log.
- The core installs light: no new core dependency for a TTL map.

## Considered options

1. Leave both mechanisms with each consumer.
2. `call.context` gains `SessionHistory`, `sanitize_history`, `replay_block` and `HistoryBounds`;
   `call.tools` gains `ApprovalStore`. Both in-process, stdlib only.
3. As 2, but `ApprovalStore` on `cachetools.TTLCache`.

## Decision outcome

Option 2. `SessionHistory` is bounded per session (`max_messages`) and in session count
(`max_sessions`, least recently used first, counted in `evicted`), so an id per request cannot
grow it without bound. `ApprovalStore` is an insertion-ordered map with a monotonic clock: an entry
is served while `clock() < staged_at + ttl_s`, at most `maxsize` are held, and `approval_staged` /
`approval_missing` go through the guarded event hook (ADR-0036).

Option 3 was rejected: a core dependency for a forty-line map, when `call` is in every install.

### Consequences

- Good: one sanitizer and one approval store for every consumer, each with its bounds tested.
- Neutral: both are in-process; a shared store is another implementation of the same
  `stage`/`pop`/`peek` surface, the consumer's.
- Bad: a consumer whose event names predate the library maps `approval_staged` /
  `approval_missing` onto its own in its hook.
