---
status: accepted
date: 2026-12-11
---

# A batch defers what an outage left unserved

Decided in the release after 2.18.0. Builds on `ports.not_the_input` (ADR-0019) and
`call.resilience.FailureBudget` (ADR-0021).

## Context and problem statement

A producer that runs one role over many items needs a loop: a few calls at once, and a rule for
an item whose call did not land. The library shipped the rule's test (`not_the_input`: the gate
refused, the backend could not serve, or the caller's code raised) and not the loop.

One consumer had written the loop seven times. Two were serial `for` loops that broke on the
first outage. Five were a semaphore around `gather`; one of those kept a flag so that calls not
yet started returned without sending, and the other four sent every remaining item into a dead
server. Three had their own exception class for "the backend is down". The flag existed because
an outage of several days had once marked every queued item as failed, and a failed item is
charged and not asked again.

## Decision

`call.batch.run(call, items, concurrency=, on_outage=, budget=)` returns a `Batch`: `done`,
`failed` and `deferred`, each in the order given, with `stopped` and summed tokens.

- **`fate(result)`** sorts one `Generated`: `done` on `ok`, `outage` when `not_the_input`,
  otherwise `failed`. Only `failed` blames the item.
- **Items are pulled one at a time.** An item not started when the run stops was never sent, and
  is deferred with no result. A call on the wire at that moment finishes and is sorted like any
  other.
- **`on_outage="defer"` (the default) stops at the first outage.** `"continue"` defers that item
  alone, for a run whose items go to different backends.
- **`budget`** is a `FailureBudget` counting `done` and `failed`. An outage is never recorded in
  it. Once it is exhausted the run stops and defers the rest.
- **Tokens are a strict sum** over the calls sent: unknown once any call was unmeasured, with
  `unmeasured` counting them.
- **`judge=` and `tokens=`** read a result that is not a `Generated`, for an item whose work is
  several calls (two seeded samples and a vote). Without `judge=` such a result is a `TypeError`.
- **An exception from `call` propagates** and cancels the calls in flight. It reaches the caller as
  itself, not as the task group's `ExceptionGroup` (kept as `__cause__`): a producer moving a plain
  loop onto `run` keeps its `except SomeError`. A call that ends cancelled while nothing cancelled
  the run stops it with a stated reason. `generate` returns a
  failure and does not raise, so a raise is a bug in the caller's own code around it.

## Consequences

- A consumer's three outage exception classes and its hand-written flags have one replacement.
- `Batch.fields()` is the run as flat fields. The library writes no log line and no metric of its
  own here: the caller's ledger row is where a stopped run is seen from outside.
- `evals.golden.fire` keeps its own semaphore. It must send every item, and `fire_one` takes the
  semaphore as a public argument.

## Alternatives considered

- **`aiometer` or `anyio` task-group helpers.** Each bounds concurrency and returns results in
  order. Neither stops pulling on a result, so the outage rule would still be written around it,
  and the bound itself is ten lines over `asyncio.TaskGroup`.
- **`run(role, items, ...)` building each prompt itself.** Rejected: rendering an item is the
  consumer's, and an item is often more than one call.
- **Cancel the calls in flight at the first outage.** Rejected: a call the server is already
  computing costs the same cancelled or not, and its answer may be good.
- **A provider batch endpoint (asynchronous, discounted).** A different thing: submitted jobs
  collected hours later. It needs its own port and has no consumer yet.
