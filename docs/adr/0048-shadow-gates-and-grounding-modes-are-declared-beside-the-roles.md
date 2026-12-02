---
status: accepted
date: 2026-12-01
---

# Shadow gates and grounding modes are declared beside the roles, and checked against them

## Context and problem statement

An acceptance gate (`Role.gates`, ADR-0028) changes what a caller receives: a reply that fails it
is refused. Arming one on a role whose replies fail it often would refuse most of that role's
work, so a consumer first runs the gate in SHADOW: the reply is kept, and the failure is counted as
"would refuse" until the rate and the caller's handling of a refusal are known. Separately, a
consumer that ships generated prose needs to say, per role, how a figure the model did not see is
kept out of the text (grounded by construction, cited spans, a post-verifier, a gate, only a
count, or no figure at all).

Both are tables the consumer owns, and both rot the same way: a role is registered and never
declared, a declaration outlives its role, a shadow gate names a grader the role does not run, or
the same grader is both shadowed and enforced. Each consumer wrote its own checks for these, and
its own test for "is this reply a gate refusal", matching the reason text the gate writes.

## Decision drivers

- The tables are evidence and stay with the consumer; the checks are not consumer-specific.
- An enforced gate is declared once, on the `Role`; a shadow table never repeats it.
- "Was this refused by a gate" must match the one prefix the gate writes, and must not read a
  malformed reply or a request fault whose reason also starts `gate:` as a refusal.
- A consumer's test that swaps its table must see the swap.

## Considered options

1. Leave the tables and their checks in each consumer.
2. Table-holding classes (`ShadowGates(table)`, `GroundingTable(table)`) built once at import.
3. Pure functions that take the consumer's table on every call, re-exported from `call.roles`.

## Decision outcome

Option 3. `call.roles` re-exports `shadow_gates`, `enforced` (read off the roles), `refused`
(outcome `invalid` and the reason starts `GATE_PREFIX`, the constant the gate itself now writes
with), `shadow_problems`, `grounding_mode` (typed `GroundingMode`), `grounding_problems` and
`by_grounding_mode`, with the `GatedRole` and `OutcomeLike` Protocols they read. Every check
returns its problems as lines (empty = consistent) and never raises, so one test lists every
disagreement at once. Option 2 would freeze the table at import: a consumer test that replaces
its module table would check the old one.

### Consequences

- Good: a consumer's gate and grounding modules shrink to their tables and the evidence for each
  entry; the checks and the refusal test have one implementation.
- Good: the refusal prefix and the gate's reason share one constant, so they cannot drift.
- Neutral: the problem wording is the library's; a consumer that pinned its own wording updates
  its test strings once.
