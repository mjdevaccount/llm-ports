---
status: accepted
date: 2026-12-03
---

# A fail-open is a counted re-send, and a call record lives as long as the call

## Context and problem statement

A consumer that routes model calls through a gateway to a local model server held two transports
of its own, below its SDK clients:

1. A fail-open: when the gateway is unreachable, the same request goes straight to the server
   (with the server's own model name), and the bypass is counted, so a gateway outage reads as an
   outage and not as health. The turn stays on the server once it failed over: re-trying a dead
   gateway on every tool round would add a connect timeout per round.
2. A recording transport: every wire request opens a work row and a lease on the busy server, and
   closes them when the call is really over. For a streamed reply that is the last chunk, not the
   response headers, and the token counts arrive in the stream's own `usage` chunk.

Both were written against the consumer's own ledger and settings, and each carried a measured
failure class the library had no tests for: an uncounted fail-open (the gateway is down and every
health read says fine), a re-sent request that carries the gateway credential to another trust
domain, a streamed call whose lease is released at the headers (the server looks idle while it is
generating), and a stream that never closes holding its lease forever.

## Decision drivers

- A fail-open nobody counts is indistinguishable from health: the counter is required, never a
  default no-op, and a counter that raises is logged, never silent.
- Only "the primary never saw the request" fails over. A status, a read timeout or a broken reply
  is the primary's verdict and comes back unchanged (a re-send there could run a call twice).
- A credential never crosses to the fallback.
- A record lives exactly as long as the call: until a streamed body closes, breaks or passes its
  bound, never past it.
- Unknown is never zero: no usage is `None`, never `{}` or zeros.
- The consumer keeps its values: its ledger, its lease, its fallback URL, its model mapping.

## Considered options

1. Leave both transports in the consumer.
2. One combined "box transport" in the library.
3. Two composable httpx transports in `adapters.http`: `FailoverTransport` (primary, fallback
   callable, required `on_failover`, per-turn `FailoverState`, optional body rewrite) and
   `RecordingTransport` (a consumer `Session` opened per request, `finish(CallOutcome)` called
   once, streamed sessions held by a helper task until the body closes or `stream_hold_s`).

## Decision outcome

Option 3. The two concerns compose (the recording transport rides under the failover one, which
marks each fallback leg with the `FAILOVER` request extension, `RESEND` or `STICKY`, so the
consumer can tell a re-send from a new call), and neither needs the other. A combined transport
would bind the library to one consumer's ledger shape.

`FailoverTransport` reads the fallback base per failover (a setting the consumer may change at
runtime); an empty base, or one equal to the primary, re-raises the primary's error. Credential and
framing headers (`DROP_HEADERS`, `transfer-encoding` included: a re-sent streamed body is re-framed
once) are dropped on every fallback request, and so are connection-level extensions (`sni_hostname`).
The primary's own path prefix is cut only on a segment boundary, so `/apiv2` under a primary at
`/api` is never re-addressed as `v2`. The query string travels with the path: a consumer that
carries a credential in the query must not fail over to a base it would not hand that credential to.

`RecordingTransport` reads a plain reply fully inside its session (an error reply is handed to
`finish` for the consumer to classify and never leaks a connection). A streamed 2xx reply is passed
up as it arrives; its session lives in a helper task so the session's context never leaks into the
caller's task, and the outcome carries the last `usage` chunk seen. `phase_bound_s` is the bound a
request declares through its httpx phase timeouts, the natural `stream_hold_s`.

A record that fails to close (the session's exit raises after the reply) is logged as
`recording_session_failed` on both paths and never breaks the call; a session that fails to open
fails the call before anything is sent. A caller cancelled while its session opens, a streamed
error reply whose read breaks, and a stream cancelled mid-read each release the session at once
with that error: never held to the bound, never recorded as a completed call. A consumer that
stops reading and closes the body is a completed call.

### Consequences

- Good: the consumer's transport module becomes a binding (its ledger row, its lease, its counter);
  the four failure classes above are tested here in both directions.
- Good: no retry lives here; each wire request is its own session, so a retry layer above counts
  each attempt.
- Bad: a stream held past `stream_hold_s` is recorded as an error while the caller may still be
  reading it; the bound is the consumer's to set from its own declared timeouts.
