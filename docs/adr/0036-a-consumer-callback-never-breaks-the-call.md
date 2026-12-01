---
status: accepted
date: 2026-12-01
---

# A consumer callback never breaks the call

Extends ADR-0001 (named outcomes, never an exception) to the code a consumer hands the library.

## Context and problem statement

The library calls consumer code back from inside a call: event hooks (`on_event` on `Hooks`,
adapters, the tee, evals and market components), `Hooks.admit`, `Hooks.on_scores`,
`Hooks.on_ok`, and a `Tracer` with its `Generation`. Each was called with no guard. A hook that
raised made `generate` raise after a successful, paid-for call and lost the reply; at the chat
deadline it killed the stream's producer before `Finished` was queued, so the consumer waited
forever. A tracer that raised on open broke the call; a raising tee hook aborted the sink loop so
later sinks never ended; and an OTel span stayed open when anything before its `end` failed.
`run_tool` already guarded its own hook and `record` already guarded the tracer, so the library
held both positions at once.

## Decision drivers

- Never raise across a port (ADR-0001). A callback is consumer code running on the call's path.
- A dropped callback must still be visible: a guard that swallows silently is a failure nobody
  reads.
- An admission hook is policy, not telemetry: when it cannot answer, the call must not proceed.
- One helper, so a new component cannot forget the guard.

## Considered options

1. Document that hooks must not raise.
2. Guard each call site by hand.
3. One guarded event hook built at construction, plus one report function for the other
   callbacks.

## Decision outcome

Option 3.

- `observability.guarded_events(hook, logger)` returns an `EventHook` that never raises. A hook
  that raises is reported as `llm_hook_failed` on the stdlib logger `logger`, carrying the event
  it dropped. Every component that accepts `on_event` builds its emitter through it.
- `observability.hook_failed(emit, hook, exc)` reports any other callback that raised
  (`on_ok`, `on_scores`, `score`, `admit`) as `llm_hook_failed` through the guarded emitter.
- `on_ok`, `on_scores` and an observation's `score` are telemetry: a raise is reported and the
  result is returned unchanged.
- `admit` is policy: a raise refuses the call as `gated` with the reason `admit hook raised: ...`,
  and nothing is sent.
- `observe` gives a tracer that raises on open a `NoopGeneration`; `PortObservation.score` drops
  a score its generation refuses or a value `float` cannot read. Both report `llm_hook_failed` on
  the stdlib logger `llm_ports.observability`: the sink that failed cannot report itself.
- `Hooks.generator_for` raising ends that tier as an `internal` failure with nothing sent; the
  route settles it like any tier's failure.
- `OtelGeneration.end` ends the span in a `finally`, whatever failed before it.

### Consequences

- Good: a reply that was paid for is never lost to consumer code; a chat stream always ends.
- Good: every swallowed failure lands as `llm_hook_failed` in a named logger.
- Bad: a consumer that relied on a hook's exception to abort a call no longer can; `admit` is the
  supported way to refuse one.
- Bad: a tally by outcome (a golden run's verdict) counts a raised `admit` as `gated`, like a
  deliberate refusal. The reason (`admit hook raised: ...`) and `llm_hook_failed` tell them apart.
- Not covered: a consumer-written `TraceHook` (the whole observation lifecycle) that raises on
  entry still propagates. It replaces the library's lifecycle, so its contract is its own.
