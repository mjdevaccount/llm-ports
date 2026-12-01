---
status: accepted
date: 2026-11-30
---

# The number grader reads the whole input, in whole words

Amends how ADR-0003's law is applied by `call.graders.numbers_from_inputs` and
`grounding.numbers.loose`; the law itself is unchanged.

## Context and problem statement

The law as a judge reads it (`grounding.numbers.law_text`) licenses a figure that appears in the
prompt, the system instructions or an attached image. The deterministic grader disagreed in two
ways.

- `generate` handed the graders the user prompt only. A figure the consumer placed in the system
  text was scored as invented, and a role gating on the grader re-asked, then refused, a correct
  reply.
- `loose` licensed a spelled number by substring: "ten" passed because an input said "content",
  "seven" because it said "seventies". Any long prompt licensed most number words by accident.

## Decision drivers

- One law: the grader and the judge must agree on what an input is (ADR-0003).
- A license is a match on the thing the reply claims, not on letters inside another word.
- No change to the `CallGrader` signature.

## Considered options

1. Add a `system` argument to every grader.
2. Hand graders `system + "\n" + prompt` as their input text; license a spelled number by whole
   word.
3. Leave the grader as it is and document the difference.

## Decision outcome

Option 2.

- `generate` and the conversation path grade, and gate, against `system + "\n" + prompt` (the
  prompt alone when there is no system text). Every grader reads the same text, so `echo` now
  also counts a sentence copied from the system text. The golden board grades the same text
  (`rows_of` carries the row's `system`), so an eval and the live call agree.
- `loose` licenses a spelled number when an input shows the same whole number word, or a whole
  number word that ends in it (a tail fragment such as "illion" is licensed by "million", as
  before). A `%` in an input still licenses "percent". "Whole" is bounded by letters, not by
  word characters: a word glued to a digit ("0million") is shown, one inside another word
  ("content", "Biten", or "éten": a letter of any script) is not. A plural ("hundreds",
  "millions") is a different word and licenses nothing.

### Consequences

- Good: a figure stated in the system text no longer fails a correct reply.
- Good: a spelled number in a reply is licensed only by that number in an input.
- Bad: a reply that spells a number the inputs only contained inside another word now fails the
  grader. That reply was never grounded; expect `numbers_from_inputs` failures to rise on roles
  with long prompts and spelled numbers.
- Bad: system text that states figures (rules, examples) now licenses them. Keep figures out of
  rule text that is not meant as input.
