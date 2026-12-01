---
status: accepted
date: 2026-11-30
---

# Facts are the producer half of slots

## Context and problem statement

`grounding.slots` (ADR-0002) consumes a map of rendered values by id. It fills `{id}` slots and
checks that every number in the filled text was rendered. Building that map was left to each
consumer, and the shape kept being rebuilt: a value, its rendered text, its source, its time,
and a marker when a source went dark. A consumer that left a dark source out of the map gave the
model no way to tell a missing input from a quiet one. A consumer that built ids by hand could
mint one the digit-free grammar cannot write.

## Decision drivers

- One id grammar: a fact id must be a slot id, checked where the fact is made.
- A dark source is said, never silently absent.
- Pure: no clock and no source policy in the library. Each consumer's windows differ.

## Considered options

1. Leave the map to consumers.
2. `grounding.facts`: a frozen `Fact` (id, family, source, kind, value, rendered, ts, url) and a
   `FactBook` that records facts and `stale:<source>` markers, with each source's window passed
   in by the caller.
3. Option 2 plus value formatters (locale-aware money, percent, compact numbers).

## Decision outcome

Option 2.

- `Fact.id` is validated against `slots.ID` at construction.
- `FactBook.fresh_at(source, ts, max_age_s)` reads a time against `asof` (a naive time
  against an aware `asof` is "no data", never a crash). A missing time is "no data"; an old
  one is recorded with its age; either way the book holds `stale:<source>`. The name leaves
  `fresh` free for a consumer's own row-reading method.
- `num` records only finite numbers, rendered by the caller's formatter; `cat` and `text`
  skip empty values; `text` is collapsed and capped at `TEXT_MAX`.
- `FactBook.rendered()` is the map `slots.fill` and `slots.problems` read.

Formatting stays with the caller (option 3 rejected): a locale library would be a core
dependency, and how a value reads is the consumer's product decision.

### Consequences

- Good: a consumer's fact sheet is `FactBook` plus its own source policy; the stale marker and
  the id check come with it.
- Good: an invalid id fails where it is minted, not as a slot the model cannot write.
- Bad: a consumer with a calendar-based freshness rule (a session, not a clock) records its
  own marker through `FactBook.stale`; the library holds no calendar.
- Not yet: the other two projections the assessment names (`docs/design/ASSESSMENT-2026-11.md`
  section 2.6). `derive.recheck` cannot read an id that holds a colon, and `evals.claims.Fact` is
  still its own `(id, text)` table. Converging them is a separate change.
