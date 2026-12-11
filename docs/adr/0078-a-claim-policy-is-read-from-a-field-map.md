---
status: accepted
date: 2026-12-11
---

# A claim policy is read from a field map

Decided in the release after 2.12.0. Builds on ADR-0031.

## Context and problem statement

ADR-0031 gave the claim judge a `Policy`: four callables that say what kind each field of a reply
is, whether it counts, which question it is asked, and what code can settle before a judge sees
it. A consumer writes those callables.

The one consumer that does keeps its reading of each field as data: a file of fields, each with a
kind, a material flag, a question and a definition. It then wrote sixty lines turning that file
into the four callables, with a lookup order (the named field, then `sentence` for prose, then
`*`), defaults for an unmapped field, and a check that refuses a typo when the file is loaded.

Nothing in those sixty lines is about the consumer's domain. The part that is, a symbol matched
against a header line, is one branch inside the pre-match.

## Decision drivers

- A field map is the natural form of a policy: one row per field, readable by whoever labels.
- A typo in a field map must fail where the map is loaded. A misspelt `kind` that falls back to a
  default judges every reply of that role under a rule nobody chose.
- A consumer's own pre-match stays the consumer's.

## Decision

1. **`claim_judge.policy_from_fields(fields, schema, pre=)`** returns a `Policy` from a mapping of
   field name to spec. A spec may hold `kind`, `material`, `ask` and `guide` (`FIELD_KEYS`).
2. **Lookup order** (`field_spec`): the leaf's field, `sentence` for a prose sentence, `*` for any
   field not named, else an empty spec.
3. **Defaults for a leaf with no `kind`**: `classify` when the schema gives its field an enum,
   `free` for a prose sentence, else `extract`. A leaf with no `ask` is asked `question_for`.
4. **`guide` is a hint**, shown to the judge as `field definition: ...` with its whitespace
   collapsed. It never rules.
5. **`pre(spec, leaf)`** is the consumer's own pre-match. It receives the leaf's spec, so a
   consumer's own spec key (a flag that a field names a symbol, say) reaches it. A ruling it
   returns is final; None falls through to the guide hint.
6. **`check_fields(fields, where=, extra_keys=)`** raises `ValueError` on an unknown key, a kind
   outside `decompose.KINDS`, or an unknown question. `extra_keys` names the consumer's own keys.
   `policy_from_fields` does not call it: a map is checked once when loaded, not per reply.

## Consequences

- The consumer keeps its file, its symbol pre-match and the context it shows the judge.
- The library does not read YAML here. The map is a mapping; where it comes from is the
  consumer's.
- A field map with one entry per role is the consumer's nesting. `check_fields` is called per
  role, with `where` carrying the file and role so the error names both.

## Alternatives considered

- **A `FieldSpec` dataclass.** A consumer's own keys then need a side channel. A mapping carries
  them, and `check_fields` gives the typo protection a dataclass would.
- **Have `policy_from_fields` validate.** It runs once per judged reply; the check belongs at load.
