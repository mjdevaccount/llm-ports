---
status: accepted
date: 2026-12-11
---

# A roster reports every call its functions made

Builds on the one `Tool` list and the one dispatch (ADR-0033).

## Context and problem statement

`ports.Tool` takes a handler that returns a `ToolOutput`. A consumer's tools are usually plain
coroutine functions that take named arguments and return data. Between the two sits the same code in
every consumer: the schema assembled around a function, the arguments spread, the answer encoded as
JSON, an exception turned into an error the model can read, and a line on a ledger.

The ledger line is the part that goes wrong. `run_tool`'s hook fires with the output the runtime
sent, so it cannot describe a call that produced none: a function cancelled by a closed stream
leaves no line at all.

## Decision outcome

`call.roster` holds the mechanism. `ToolSpec` declares one function; `Roster` serves the list as
`Tool`s and reports each call as a `RosterCall`, written before the answer or the error leaves, with
cancellation caught, reported and raised again. An unknown name is reported too. What the line says
about an answer that came back but says something failed is the consumer's (`note`), and so is where
the line goes (`on_call`).

`run_tool` keeps its hook. It reports what the model was shown and how much was cut; a roster reports
what the function did. A consumer that needs one line per call uses the roster's.

Deriving the schema from the function's type hints was considered and left out: the descriptions of
the arguments are written for the model, and several libraries already derive a schema for a caller
who wants that.

### Consequences

- Good: one declaration serves every runtime, and a call that was cancelled leaves a line.
- Neutral: the schema stays a JSON Schema fragment the consumer writes.
