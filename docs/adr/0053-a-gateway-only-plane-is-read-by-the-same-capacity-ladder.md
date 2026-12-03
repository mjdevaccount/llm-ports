---
status: accepted
date: 2026-12-03
---

# A gateway-only plane is read by the same capacity ladder, and a busy server is a lease count

## Context and problem statement

`market.capacity` (ADR-0045) left every `CapacityOracle` to the consumer. Two of the first
consumer's oracle parts turned out to be generic:

- A deployment with no local model server at all, only a gateway in front of cloud lanes. "Is the
  server there?" becomes "is the gateway there?", and the consumer had written that oracle by hand:
  read the gateway probe, read the work switch, fold them through `observe`, log each flip.
- "Is the local server busy?" No single queue sees every call to a local server (most calls are
  claimed from tables, not queued), so each client wraps its call in a lease and a scheduler that
  wants the server only when idle reads the count. The consumer held this as a module-level integer.

The second consumer would copy both.

## Decision drivers

- One ladder: the gateway-only reading must go through `observe` and `classify` unchanged, so its
  admissions read exactly like a local server's.
- Unknown is never down: a gateway probe that broke is dark telemetry, as for any server probe.
- A flip that nobody hears is a failure that lands nowhere: the oracle may not be constructed
  without saying where a flip goes.
- A broken logger must not turn a reading into an error.

## Considered options

1. Leave both in each consumer.
2. A gateway oracle that takes a URL and does its own HTTP.
3. `GatewayOracle` over two injected async callables (a gateway probe returning `ports.Health`,
   the work switch) with a REQUIRED `on_flip` hook; `InFlight`, a per-instance lease counter.

## Decision outcome

Option 3. `market` imports no HTTP client; the probe is whatever the consumer already has (a
`Probe.probe`, or a fold of its gateway health read into `Health`). The work switch is read on its
own, so a switch that raises is `work_enabled=None` (the ladder's `probe_dark`), never a dark
server. A probe that raises is dark with its exception TYPE as the reason, never its message. There
is no `busy` on a gateway-only plane. `gateway` mirrors the answer so the ladder's gateway rung
never contradicts its server rung.

`InFlight` is a plain counter around an async context manager: safe under asyncio with no lock
(no await between the increment and the decrement), released on error and on cancellation, one
instance per process per server. It answers "how many", not "which": a per-source gauge is the
consumer's.

### Consequences

- Good: the consumer's oracle and gauge become bindings (its values: which probe, which switch,
  which logger).
- Bad: `InFlight` is not thread-safe; a consumer calling the server from worker threads needs its
  own lock.
