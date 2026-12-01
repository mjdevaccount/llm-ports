---
status: accepted
date: 2026-12-01
---

# A working Citer, its citation grammar, and a fail-soft verify

## Context and problem statement

The library declares the `Citer` and `Grounder` ports and ships an HTTP `Grounder`. It does not ship
a working `Citer`: its only one is `testing.StubCiter`. A consumer that wants cited answers has to
build three things itself:

- a per-call output type whose citation field can only hold the ids the call was given;
- the generation with one re-ask on audit problems;
- the loop that sends each claim through a `Grounder` and survives an unreachable judge.

Each piece has a trap that is easy to fall into:

- A length cap stated only as `maxLength` beside a `pattern` can be dropped by a schema-to-grammar
  compiler. The model then writes until its token budget runs out and the JSON is cut.
- An audit result that is re-asked and then silently dropped hides what the model got wrong.
- A judge that times out is easy to read as "unsupported" (dropping good claims) or as
  "supported" (passing unchecked ones).

The HTTP adapter's `GrounderUnavailable` lived in `adapters.http`. A core loop could only catch it by
class name, because core code may not import an adapter.

## Decision drivers

- The `Citer` contract (only given ids are cited) is enforced by the grammar, not checked after.
- Problems are reported, never hidden; the caller prunes.
- An unreachable judge is said, never guessed.
- No new dependency: pydantic and `call.generate` already do the work.

## Considered options

1. Leave the citer to consumers.
2. `rag.cite`, with three pieces:
   - `citation_schema(chunk_ids, ...)` builds the output type;
   - `GenerateCiter` is the `Citer` over `call.generate`;
   - `verify(items, grounder)` runs a fail-soft entailment pass.

   `GrounderUnavailable` moves to `ports`, as the one exception the `Grounder` port names.
3. Option 2, with `verify` also deciding which claims to drop.

## Decision outcome

Option 2.

### `citation_schema`

- `evidence_ids` is a list of literals drawn from the call's ids (at least one, at most
  `max_evidence`).
- The claim text's cap is inside its pattern (`grounding.slots.capped_pattern`).
- Every level forbids extra keys.
- Caller fields go before `claims`, after it, or inside each claim, in that property order.
- No ids raises `ValueError`, because a call that can only fail is not made.

### `GenerateCiter`

- No chunks returns an empty answer with no model call.
- An optional validator earns the role's re-asks. Its problems after them land in
  `extras["problems"]`.
- The parsed output rides in `extras["output"]`, so consumer-specific fields reach the consumer
  without the library naming them.
- A non-`ok` call raises `GenerationFailed`. The `Citer` contract is that a failure propagates,
  as `GenerationFailed`'s own docstring already says.
- `call_path=` replaces `call.generate` with a consumer's own facade over it (admission, clocks,
  per-call hooks), called with the same keywords. A citer that bypassed that facade would
  silently drop what it does.
- `CitedAnswer.model` is the model that answered (`Generated.answered`), then the requested one,
  then the role's.

### `verify`

- Each claim with evidence is judged in a thread.
- `GrounderUnavailable` ends the run as `unavailable`, with the remaining verdicts `None`.
- Any other exception propagates: a bug is not an outage.
- No grounder returns `not_configured`.

### `GrounderUnavailable`

`GrounderUnavailable` is defined in `ports`. `adapters.http` imports it, so the name it exports is
the same class.

Option 3 is rejected: which claims to drop, and whether an `unavailable` judge degrades the result,
is the consumer's policy. `Verified.unsupported` names the indexes.

### Consequences

- Good: a consumer's citer is a `schema_for` and a `validate`. The id grammar, the cap, the re-ask
  and the reporting come with it.
- Good: a core loop catches `GrounderUnavailable` by type, not by name.
- Bad: a consumer moving from its own citer must map three things itself: `gated` arrives as
  `GenerationFailed.outcome == "gated"`, not as its own exception; its fields come from
  `extras["output"]`; the latency key is `latency_ms`.
- Bad: rendering the chunks into the prompt stays with the caller. The library does not know the
  corpus's shape.
