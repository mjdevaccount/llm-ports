---
status: accepted
date: 2026-12-01
---

# Claims over facts: code lists what holds, the model only picks

## Context and problem statement

`grounding.facts` gives a model the values it may cite. It says nothing about the comparisons a
reader draws between them: "a is above b", "a rose since the last read", "b changed". A model
asked to write such a claim freely, then checked, mostly gets it wrong in one way: it states a
comparison that is simply false ("rose" on a value that fell, "changed" when nothing did). In the
measurement this module was lifted from, most retries and dropped lines on a small model were
false comparisons, not bad numbers. The model cannot see which of a few hundred combinations
hold; code can, cheaply and exactly.

## Decision drivers

- A false comparison should be impossible to emit, not caught after the fact.
- The check that decides "true" is one function, so the offer and the re-check cannot drift.
- No dependency: three small relation tables over the fact table already in the library.

## Considered options

1. Leave comparative claims to consumers, checked after generation.
2. A rule engine (`business-rules`, `durable_rules`): general, untyped over this fact table,
   and far heavier than the three relation families needed.
3. `grounding.claims`: `Claim(subject, relation, object)`, one `check` over `facts` and a
   baseline `prev`, `candidates` (which comparisons are worth offering, chosen by the caller's
   `compare` map) and `true_claims` (the candidates `check` passes).

## Decision outcome

Option 3. The relations are fixed and small:

- now, between two numbers: `above`, `below`, `near` (within `near_frac` of the object);
- since the baseline: `crossed_above`, `crossed_below` (the subject changed side of the object),
  `rose`, `fell` (a number against its own baseline), `flipped` (any value changed).

`TRANSITIONS` names the second group: a true transition claim is news even when its words were
said before, which a consumer's no-repeat memory needs to know.

A stale fact (`facts.STALE_FAMILY`) is never evidence. A number is an `int` or `float`, finite,
never a `bool`; a string that parses as a number is not one, because in a typed fact table a
string in a numeric place is the error itself.

The caller keeps what is its own: which subjects are compared with which objects, how near is
near, and what a claim is used for.

### Consequences

- An output grammar built from `true_claims` cannot state a false comparison; `check` still
  re-judges every claim, so a candidate that fails there is a bug in the offer, not a model error.
- `check`'s reasons are stable strings a re-ask can carry.
- No new dependency.
