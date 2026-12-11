---
status: accepted
date: 2026-12-11
---

# A cached read has one read in flight

Decided in the release after 2.13.0. Builds on ADR-0018.

## Context and problem statement

ADR-0018 gave the control plane `LastKnown`: a value read at most once per TTL, the last known one
served when a read fails. `get` ran the read inside the caller. Three things followed.

- **A burst at expiry read once per caller.** Every call that found the value stale started its
  own read. The gate is read on the call path, so the calls of one busy second each read the
  store.
- **A process with no boot read refused its first call.** `GateCache.check` is sync and fails
  closed before the first read. A consumer wrote the fix beside the cache: one shared task for the
  first read, awaited by every first caller, plus a sync variant that starts it and does not wait.
- **A caller on a deadline could not use it.** A metrics scrape must answer inside its timeout. The
  consumer wrote a second cache for that: serve the last value, refresh behind it, wait a bounded
  moment only before the first read.

Both hand-written pieces are the same mechanism: one read in flight, shared.

## Decision drivers

- A store is read once per TTL, whatever the number of callers.
- Whether a caller waits is the caller's choice; the read is the same read.
- `get` keeps its contract: never raises, last known on a failure, a failed read fresh for one TTL.

## Decision

1. **`LastKnown` runs its read as a task of its own**, at most one per event loop. Every method
   below joins it.
2. **`get()`** returns at once while fresh, else awaits the shared read.
3. **`ensure()`** awaits the first read when none has succeeded and returns `known`. It never
   reads once the value is known.
4. **`kick()`** is sync: it starts the shared read when the value is stale and a loop is running,
   and returns whether one is running.
5. **`latest(cold_wait_s=)`** returns the last known value at once and starts the shared read when
   stale. Before the first successful read it waits up to `cold_wait_s`.
6. **A caller that is cancelled or times out does not cancel the read.** The others still get it.
7. **A task left on another loop is not awaited.** A second `asyncio.run` starts a new read.
8. **`GateCache.ensure()` and `GateCache.kick()`** are the same two on the gates.

## Consequences

- The read runs in the context of the caller that started it. A read that depends on a context
  variable of one particular caller was already wrong under a TTL; it is more visibly wrong now.
- A caller's own timeout around `get` no longer stops the read. A read that must be bounded bounds
  itself.
- `forget` drops the reference to a read in flight; that read may still land afterwards. `forget`
  is for tests and a re-seeded store, where nothing is in flight.

## Alternatives considered

- **A general cache library** (stale-while-revalidate, lock, failover as decorators). The value
  here is not a memoised function: it has `known`, `prime`, `forget` and an event on a failed
  read, and `GateCache.check` judges it synchronously. Wrapping a decorator cache to recover those
  is more code than the forty lines added.
- **Leave `get` inline and add the shared task only to the new methods.** Then `get` and `ensure`
  racing at boot read twice, and the burst at expiry stays.
