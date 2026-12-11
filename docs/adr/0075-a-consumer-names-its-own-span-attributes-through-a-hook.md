---
status: accepted
date: 2026-12-11
---

# A consumer names its own span attributes through a hook

Decided in the release after 2.11.0. Builds on ADR-0007 and ADR-0025.

## Context and problem statement

`OtelTracer` writes each generation as a span whose attribute names are pinned to one commit of
the GenAI conventions, plus a few of the library's own. It took no attribute from its consumer.

A consumer groups its cost by a dimension of its own, one the conventions do not have. To get it
on the span it subclassed `OtelTracer`, called `super().start_generation(...)`, and set the
attribute on the returned generation's private `_span`. The subclass depends on a field the
library never promised. A refactor that renames it removes the attribute, and the only thing that
would notice is that consumer's own test.

## Decision drivers

- A consumer can add its own attributes without reading a private field.
- The library's guarantees about a span hold whatever a consumer adds: no body, and its own
  attribute names mean what the conventions say.
- A consumer's bug in telemetry never costs a model call or a span.

## Decision

1. **`OtelTracer(span_attributes=...)`** takes a callable `(name, opening metadata) -> mapping`.
   It is called once per generation, before the span opens. Its result is set on the span with
   the library's opening attributes.
2. The hook is never passed the input. The invariant "no body is ever carried" is about what the
   library hands out, and it hands the hook nothing that holds a body.
3. A key is dropped when it starts with `gen_ai.`, `llm_ports.` or `error.`
   (`RESERVED_PREFIXES`), or when the library already set it. A None value is dropped.
4. A hook that raises adds no attribute. The span opens and ends as it would with no hook.
5. The attributes are on the span only. They are not dimensions of the duration histogram or the
   token counters.

## Consequences

- The consumer's subclass is deleted; its attribute is one lambda at construction.
- A consumer cannot forge `gen_ai.request.model` or mark a span as an error through the hook.
- A consumer that returns an unbounded value (a user id) puts it on spans, which is what spans
  are for. It cannot reach a metric label through this hook, so it cannot raise metric
  cardinality.
- A dropped key is silent. A consumer that names a reserved key sees no attribute; the rule is in
  the module docstring and in this record.

## Alternatives considered

- **Copy every metadata key to the span.** Metadata carries values that are not attributes
  (nested mappings, long strings) and names the consumer did not choose as span names.
- **A public `OtelGeneration.span` property.** It gives a consumer the whole span, including
  `set_status` and the reserved names, for the life of the call. The hook gives it one mapping at
  open.
- **Attributes at `end` too.** No consumer needs it yet; the end payload already carries the
  outcome under the library's names.
