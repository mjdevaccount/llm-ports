---
status: accepted
date: 2026-12-01
---

# A consumer's judge rules are data: an `extends:` chain, drops, and a duplicate id refused

## Context and problem statement

`evals.judge.rubric` states the judge's generic laws and takes a consumer's extra rules as
`rules=` lines. Those rules (what a field means in the consumer's inputs, which equivalences hold)
change more often than code and are versioned: a new rules file usually restates its parent with a
few rules replaced or retired. Kept as prose in code, every version is a copy; kept as files with
no loader contract, a duplicated id silently shadows another, a cycle recurses, and a drop of a
rule that does not exist hides a typo.

Some rules cannot be judged by reading at all (arithmetic, date comparison, string matching), and
some entries cite gold case ids; a rubric that quoted those would grade the judge on its own
answer key.

## Decision drivers

- One loader contract for rules-as-data, refusing every malformed chain by document name.
- The consumer owns where files live, how they are parsed and which roles get which rules.
- A judge is never asked to do what code computes, and never sees a fixture.

## Considered options

1. Leave the loader with each consumer.
2. `evals.judge` gains `resolve_rules` (over a `read(name)` callable the consumer passes),
   `judge_lines`, `render_rule`, `code_checked` and `RulesInvalid`.
3. As 2, with the library reading files from a directory.

## Decision outcome

Option 2. A document has `rules:` and `equivalences:` entries with ids, may `extends:` one parent
(a child's id replaces the parent's) and `dropped:` an inherited id. `resolve_rules` raises
`RulesInvalid` naming the document for a non-mapping, an entry with no id, an id twice in one
document, a cycle, or a drop of an id nothing defines. `judge_lines` renders the rules a judge can
apply by reading (`check: code` / `code:<...>` skipped) from a fixed set of keys, so `fixture` and
`note` never reach the rubric.

Option 3 was rejected: file layout and parsing are the consumer's, and a callable keeps the loader
pure and testable with an in-memory mapping.

### Consequences

- Good: one chain contract; a malformed rules file fails at load, naming itself.
- Neutral: caching and the role map stay with the consumer.
