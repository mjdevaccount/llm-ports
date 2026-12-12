---
status: accepted
date: 2026-12-11
---

# A conversation turn ends once and survives a lost session

Builds on the `Chat` port (ADR-0023), the chat over an agent loop (ADR-0034) and the bounded
history (ADR-0046).

## Context and problem statement

A `Chat` is stateless by design and its stream ends in one `Finished`. A screen that shows a
conversation needs a little more around every call, and a consumer writes it once per backend:

- An endpoint that keeps nothing must be sent the earlier turns. A runtime that keeps its sessions
  must be sent an id, and its sessions can vanish with the machine or container that held them. The
  user then sees an error on a thread that was fine a minute ago.
- `Finished` can carry a failure, the code around the call can raise, and a stream can be cut. The
  screen needs one ending in every case; a connection that just closes looks like a short answer.
- A reply can arrive only on the result, with no delta before it, and the screen stays empty.
- When several assistants are offered, one whose health check raises can fail the whole health page.

## Considered options

1. Leave it to each consumer.
2. Put sessions in the `Chat` port. Every adapter would then hold state or pretend to.
3. A function over an attempt: the caller opens a stream for a session id and the earlier turns, and
   the function decides what to open, when to open it again, and how the turn ends.

## Decision outcome

Option 3. `call.conversation.converse` takes an `Attempt`, so it works over a bare adapter and over
`call.stream` with a role, its gate and its trace, and the port is unchanged. Whether the backend
keeps sessions is one argument: `lost`, the predicate that recognises a lost one. Without it the
backend is stateless.

A lost session is tried again once, and only when the first attempt had yielded nothing. The
predicate for the agent runtime (`adapters.claude_agent_sdk.session_lost`) reads an exit code that
other failures share, so the second attempt may fail the same way; it costs one start and then ends
as that failure.

The attempts are handed to `on_attempt` with `recovering` set on the lost one. A restart with open
threads is routine, and a ledger that counted those as failed calls would raise an alarm on every
restart.

The events stay the `Chat` port's. Frame names, citations and cards belong to the consumer's screen.

`call.assistants.Assistants` holds the assistants by id. It does not fall back from one to another:
answering with a different model than the one asked for is the consumer's decision to show.

### Consequences

- Good: one ending, one recovery and one empty-reply rule for both kinds of backend.
- Good: a broken assistant is a row on the health page, not a failed page.
- Neutral: the history is in-process; a restart that loses both the session and the ring needs the
  client's replay (ADR-0046) to have seeded the ring.
