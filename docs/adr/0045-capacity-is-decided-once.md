---
status: accepted
date: 2026-12-01
---

# Capacity is decided once: one reading, one ladder, the consumer's oracles

## Context and problem statement

A local-first deployment runs its model calls on a self-hosted model server, often behind a
gateway, and lets some roles fall back to a cloud lane. Every scheduler, view and gate in such a
deployment asks the same question, "can this call land now?", and left alone each one answers it
with its own probe and its own idea of what an unanswered probe means. Two answers drift: one
gate reads a probe that timed out as "busy" and waits forever, another reads it as "up" and shows
a false green, a third opens a breaker on it.

The `Probe` port (ADR-0022) already fixes one half of that: a probe's `unknown` means the probe
failed, never that the backend is down. What was missing is the other half: one ladder that turns
the server, gateway and operator-switch answers into a per-role admission.

## Decision drivers

- One answer, so every consumer of "can it land" agrees.
- An unanswered probe is never "down", never "busy", never a green.
- A role whose output must come from the local model (an embedding space) has no cloud lane,
  whatever else it is flagged.
- The operator's own off switch is intended silence, not an outage.
- The I/O (which endpoints, which latches, which cache) is deployment-specific; the ladder is not.

## Considered options

1. Leave the ladder in each consumer, sharing only the `Probe` port.
2. A `Capacity` reading, a pure `classify` ladder and a `CapacityOracle` Protocol in
   `market.capacity`; the oracles stay with the consumer.
3. Make `classify` a `Probe` consumer that does its own I/O.

## Decision outcome

Option 2. `market.capacity` holds `Capacity` (state `up|busy|down`, telemetry `ok|dark`, a
tri-state gateway and work switch, the reason and the time), `Admission` (`ok`, `status`, `code`,
`reason`), the `classify` ladder, `observe` (three probe answers into a reading), `capacity_from`
(the same from `ports.Health`, `unknown` read as dark) and `TransitionLog` (one event per
(state, telemetry) flip). The status a view shows and the admission a role gets are separate
fields, because they differ on purpose: an operator's off switch is status `ok`, admission
refused; a cloud-capable role against a down server is status `down`, admission granted.

Codes are neutral (`local_down`, `local_busy`, `cloud_lane`, ...); the operator-facing wording is
the consumer's (`reasons=`), with a neutral default. A consumer whose gauge labels predate the
library maps codes onto its labels in its own code.

Option 3 was rejected: the oracle's I/O is the deployment-specific part (status endpoints, GPU
latches, caches), and a library that did it would either grow every consumer's probes or force
one consumer's.

### Consequences

- Good: every gate reads one ladder; the whole matrix (24 cells) is pinned in the library's tests.
- Good: the `Probe` port and the ladder share one rule for `unknown`.
- Neutral: the oracles, their caches and their probes remain the consumer's code.
- Bad: a consumer moving onto the library renames its codes or maps them, once.
