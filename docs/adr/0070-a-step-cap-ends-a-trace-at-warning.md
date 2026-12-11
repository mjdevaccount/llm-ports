---
status: accepted
date: 2026-12-11
---

# A tool loop stopped at its step cap ends its trace at WARNING, not ERROR

Decided in the release after 2.7.0. Builds on ADR-0023 and ADR-0025.

## Context and problem statement

`call.stream` ended the observation in error for every outcome but `ok`. A tool loop that reached
`max_steps` with a tool call still pending is `truncated` (`provider_code="max_steps"`), so it was
written to the trace sink at level ERROR and emitted `llm_call_failed`.

The step cap is a bound the caller sets. A consumer that runs a research loop in rounds gives each
turn the rounds it has left and writes the answer from what the tools returned when they run out.
On one such consumer, measured over ten hours, 37 of 86 turns stopped at the cap, and every one was
handled. Each was counted as an error. An error rate that is mostly a designed path cannot show a
real failure, and the library already disagreed with itself: the same turn emitted
`llm_max_steps` at WARNING.

## Decision drivers

- An error level means the call failed, so an alert on it can be acted on.
- Why a call stopped stays visible on the trace.
- A reply the token ceiling cut stays an error: its content is incomplete and the caller set no
  step budget for it.
- A trace hook that is not the library's own keeps working unchanged.

## Decision

1. **The port's level vocabulary gains `"WARNING"`**: the call returned what it had at a bound its
   caller declared. `Generation.end` documents it beside `"DEFAULT"`, `"ERROR"` and `"CANCELLED"`.
2. **`PortObservation.warn(status)` marks the open observation**; the clean exit then ends it at
   WARNING with that line. `fail` and `cancel` still win.
3. **`call.stream` marks a step-capped turn and does not raise inside the trace.** The result is
   unchanged: `truncated`, `provider_code="max_steps"`, the tool messages returned. It emits
   `llm_max_steps` and no `llm_call_failed`.
4. **The sinks carry it.** The Langfuse tracer sends level WARNING with the status line. The
   OpenTelemetry tracer sets no `error.type` and no error status for it.

## Considered options

- **Every `truncated` outcome at WARNING.** A length-cut structured reply is unusable; moving it
  off the error level would hide a real defect.
- **A per-call flag that names the outcomes a caller handles.** More surface for one case; both
  known tool-loop consumers handle the step cap the same way.
- **Leave it and filter in each consumer's dashboards.** The level is written once at the source;
  every reader would have to repeat the filter and a new reader would not know to.

## Consequences

- A consumer that counted ERROR-level generations to find step-capped turns reads WARNING, or the
  `llm_max_steps` event.
- A trace hook that yields its own `Observation` (not `PortObservation`) ends a step-capped turn
  cleanly, with no level; before, it ended in error.
- `PortObservation` gains one public method.
