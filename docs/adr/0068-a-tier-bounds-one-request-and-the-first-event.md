---
status: accepted
date: 2026-12-11
---

# A tier bounds one request and the first event, inside the call's deadline

Decided in the release after 2.6.0. Builds on ADR-0021 and ADR-0022.

## Context and problem statement

ADR-0021 gave a call one wall-clock deadline and named two bounds inside it: `Deadline.attempt_s`
on one wire request and `Deadline.first_event_s` on a streamed reply's first event. The adapters
enforce both. Nothing set them: `call.generate` and `call.stream` built `Deadline(total_s=...)`
and a tier or role had no field for either.

So one request could spend the whole deadline. `timeout` is a default `fallback_on` kind
(ADR-0022), but a primary tier that hung used up the budget the fallback tier needed, and the
call ended `timeout` / `total` with the fallback never asked. A server that accepted the request
and then sent nothing looked the same as one that was generating slowly.

Three smaller gaps sat beside it:

- A request cut by `attempt_s` was reported with `phase="total"`, the same as the call's own
  deadline.
- The chat facade passed the deadline down and trusted the `Chat` to end at it. `call.generate`
  cuts off a generator that does not (`DEADLINE_GRACE_S`); `call.stream` did not.
- Both chat adapters hand events from the call's task to the consumer over a queue, and the
  consumer waited on the queue alone. A task that ended without putting `Finished` left it
  waiting forever.

## Decision drivers

- A hung or silent primary leaves time for a retry or a fallback tier.
- The bounds are declared where the timeout already is: the tier, with a role override.
- The outer deadline stays the only bound on the whole call (ADR-0021 decision 3).
- A table that names neither bound loads to the same fingerprint as before.

## Decision

1. **A tier names two inner bounds by ladder rung**: `attempt_timeout` and `first_event_timeout`,
   read to `Tier.attempt_timeout_s` and `Tier.first_event_timeout_s`. A name that is no rung is
   `TableInvalid` at its path. `Role.attempt_timeout_s` and `Role.first_event_timeout_s` override
   them, in seconds. A bound that is not a positive finite number is a `ValueError` when the tier
   or role is built.
2. **The facade passes them on the call's own deadline.** `Role.bounded(clocks)` is the started
   deadline with the tier's inner bounds; each fallback tier gets its own. The start and the total
   are shared by every tier, as before.
3. **A role with a first-event bound is streamed.** The bound is a bound on a stream, so
   `call.generate` sets `stream_internally` on the request rather than send a bound the wire would
   never apply.
4. **A request cut by its own bound is `timeout` with `phase="attempt"`**, a new `Phase` value.
   `phase="total"` now means the call's deadline and nothing else.
5. **`call.stream` ends a `Chat` that runs `DEADLINE_GRACE_S` past the deadline** with a
   `timeout` / `total` result and closes it, as `call.generate` does a generator.
6. **A chat adapter's stream waits on the queue and the task together** (`adapters._pump`). A task
   that ends without `Finished` ends the stream with one `internal` failure that names how it
   ended.

## Considered options

- **A per-phase HTTP timeout as the request bound.** A slow trickle of bytes never trips a read
  timeout; ADR-0021 ruled it out as a deadline. `attempt_s` is a wall-clock bound on the request.
- **Seconds on the tier instead of a rung name.** The ladder is where a consumer's own ordering
  rule (`check_ladder`) reads its bounds; a number beside it would be outside that check.
- **A default attempt bound** (for example a share of the total). A slow local model legitimately
  spends most of its deadline in one request; a default would cut calls that work today.
- **Fallback for chat.** A conversation runs on the role's own tier (ADR-0023). Falling back
  before the first event is possible and is not decided here.

## Consequences

- A consumer opts in per tier. With `attempt_timeout` set and a `timeout` rule in the tier's wire
  policy, a hung request is retried; with a fallback tier listed, the call moves on with what is
  left of the deadline.
- A tier fronted by a server that loads a model on demand needs a first-event bound longer than
  its cold load, or none. The library does not yet ask the server whether it is loading.
- `Phase` gains `"attempt"`. A consumer that counted `phase="total"` to find attempt cut-offs
  reads `"attempt"` instead.
- `Tier` and `Role` each gain two optional fields, last in the dataclass.
