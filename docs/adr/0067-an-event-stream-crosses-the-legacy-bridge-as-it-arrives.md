---
status: accepted
date: 2026-12-11
---

# An event stream crosses the legacy bridge as it arrives

Decided in the release after 2.6.0. Amends ADR-0009.

## Context and problem statement

ADR-0009 put `LegacyTransport` between the adapter's httpx2 client and a caller's legacy httpx
transport, and had it read every reply whole: "the adapter's calls do not stream". That stopped
being true. The chat port streams (ADR-0023), and a generator role may stream internally so that a
cancelled call closes its connection (ADR-0021). The library's own `RecordingTransport` and
`FailoverTransport` are legacy httpx transports, so a consumer that mounts either one rides the
bridge on every call.

Through the bridge a streamed reply reached the client only after its last byte. A chat caller saw
every delta at once at the end, time to the first event equalled the whole generation, a
first-event bound would have measured the whole reply, and closing the httpx2 response could not
close the connection the server was still writing to.

## Decision drivers

- A caller of `Chat.stream` sees the first event when the server sends it, whichever library its
  transport is written against.
- Closing the client's response closes the server's connection.
- A reply that is not a stream keeps the 2.x behaviour exactly, error translation included.

## Considered options

1. Relay every reply lazily.
2. Relay a 2xx `text/event-stream` reply lazily; read any other reply whole, as before.
3. Ship httpx2-native twins of `RecordingTransport` and `FailoverTransport` and leave the bridge.

## Decision outcome

Chosen option 2, in `adapters.pydantic_ai._wire`:

- A reply with a status under 400 and a `text/event-stream` content type is returned at once, its
  body an httpx2 byte stream over the legacy response's decoded chunks. Closing the httpx2
  response closes the legacy one.
- A legacy `httpx.TransportError` raised while the body is read re-raises as the httpx2 error of
  the same name, chained, exactly as one raised before the headers does.
- Every other reply, an error reply typed as an event stream included, is read whole and closed
  before it is returned.

Option 1 moves a read error on a plain JSON reply from the send to the first read for no gain: the
client reads such a body whole anyway. Option 3 doubles two transports and still leaves a
consumer's own legacy transport buffered.

### Consequences

- Good: a streamed call through any legacy transport delivers events as they arrive, and
  `RecordingTransport`'s held-stream record sees a stream.
- Good: a cancelled streamed call closes the legacy response, so the server can stop generating.
- Neutral: the content type decides. A server that streams under another content type is still
  read whole.
- Not covered: the wire capture still records no response headers for a streamed reply, so a
  gateway's deployment and cost are not read on one.
