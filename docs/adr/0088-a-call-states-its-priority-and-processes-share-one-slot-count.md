---
status: accepted
date: 2026-12-11
---

# A call states its priority, and processes can share one slot count

Decided in the release after 2.18.0. Builds on the `Limiter` port and `LocalLimiter` (ADR-0021).

## Context and problem statement

`LocalLimiter` caps how many calls one process sends to one group of models, first come first
served. Two things were left to whatever sits in front of the model.

**Who goes first.** A person waiting on a reply and a background fill of ten thousand items took
the same queue. The only difference a caller could state was its wire policy: how many times to
retry a 429, and how long to wait between tries.

**How many processes there are.** One consumer runs about fifteen processes against a model
server with three slots. Each process counted only its own calls. A gateway capped each model
alias at one request and answered 429 to the rest. Its background policy retried a 429 up to 45
times, and which waiting process got the next free slot was decided by whose retry timer fired
first. The longest such wait measured was 158 seconds.

A gateway queue was looked at first. The gateway in use documents request priority as a beta
"for testing only", honours it on chat completions and not on embeddings or rerank, and its
queue across instances needs a key-value server the deployment does not run. Calls that reach
the model server without passing the gateway (a rerank, a direct research call) would not be in
that queue at all.

## Decision

- **`Priority`** is `interactive`, `standard` or `background`, served in that order
  (`ports.PRIORITIES`, `priority_rank`). `GenRequest.priority` and `ChatRequest.priority` carry
  it; `standard` is the default.
- **A tier names it** (`[tiers.<name>] priority = "interactive"`), and a `Role` can override its
  tier (`Role(priority=...)`). A table that names none keeps its fingerprint. A call that falls
  back to another tier keeps the priority it started with.
- **`Limiter.slot(group, priority="standard")`.** Among calls waiting for one group, a better
  class is served first, and one class in arrival order. `LocalLimiter` does this in a process.
- **`SlotStore`** is a new port: where processes count the slots of a group. An entry is a
  holder, waiting or holding, with a lease on the store's own clock. `claim` is atomic per group;
  a lapsed entry counts as absent. A waiter takes a slot when the slots held plus the waiters
  ahead of it number fewer than the group's size, so two free slots serve two waiters in
  whichever order they ask.
- **`SharedLimiter(store, slots)`** is the `Limiter` over a `SlotStore`. A call joins the queue,
  polls until it is its turn, renews its lease while it holds the slot, and releases on exit.
- **A store that fails does not block a call.** A store call that raises, or does not answer
  within `store_timeout_s` (5 s, and never more than a third of the lease), counts as failed.
  The call runs without a shared slot, its place in the queue is dropped, the event
  `slot_store_failed` is emitted, and `stats()` counts it. What caps the backend then is what
  capped it before.
- **The library ships no store for a real database.** `testing.MemorySlotStore` is the reference,
  and `conformance.check_slot_store` is the contract a consumer's store is tested against.

## Consequences

- **`Limiter.slot` gained a parameter.** A `Limiter` written against the old signature raises
  `TypeError` when an adapter passes the priority. `LocalLimiter` is the only implementation the
  library ships; a consumer with its own adds the parameter.
- Priority is strict. A `background` call waits as long as better calls keep arriving; its
  deadline, or the limiter's `max_wait_s`, is what ends the wait.
- A waiting call costs one store round trip per poll (0.25 s at first, 2 s at most). A held slot
  costs one every third of its lease.
- A process that dies holds its slot until its lease lapses (30 s by default).
- A call cancelled while its `claim` is in flight can leave a held entry nobody renews, when the
  store commits the claim after the release that follows the cancel. The lease ends it.
- `PydanticAIEmbedder` and `HttpReranker` take `limiter=`, `group=` and `priority=` at
  construction: an embedder holds one slot per batch, a reranker one per call. Neither port's
  request carries a priority, so the class is the adapter instance's.
- A chat takes a slot per model request, not per call (2.22.0): it is given back while the tools
  run. Held for the call, one slow tool kept the whole group waiting, and a tool that called its
  own group waited for its caller. A chat with many steps can lose its place between two of them
  to a better class.
- `check_slot_store` runs one caller at a time. It does not prove that two claims racing for the
  last slot never both win; a store's author proves that against the store.
- `slot_lost` is emitted when a renewal finds the lease gone. The call is not cancelled: the
  server is already computing it.
- With a shared count in front, a gateway's 429 becomes rare, and a long 429 retry ladder can be
  shortened by the consumer that wrote it.

## Alternatives considered

- **The gateway's own priority queue.** Rejected for the reasons above: beta, chat only, and
  blind to calls that do not pass it.
- **A lock per slot held on a database session.** Rejected: one dedicated connection per call in
  flight, and a pooler in transaction mode cannot hold one.
- **The server's own queue.** The model server queues in arrival order with no priority, and the
  gateway in front sheds before the queue is reached.
- **Aging, so a waiting background call is promoted.** Not built: no measured starvation yet,
  and `SlotStore.load` gives the waiting count to measure it with.
- **Fail closed when the store raises.** Rejected: a database blip would stop every model call,
  and the backend still has the cap it had before this change.
