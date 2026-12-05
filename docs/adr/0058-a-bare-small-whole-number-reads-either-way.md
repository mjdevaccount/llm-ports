---
status: accepted
date: 2026-12-05
---

# A bare small whole number reads either way in free prose

Decided in 2.1.0. Amends ADR-0038: a spelled number is still licensed by the same whole word in
an input, and now also, in free prose, by the same small whole number printed bare as digits (and
the reverse). The judge's statement of the law (`law_text`) is unchanged: it already says a figure
is licensed "as digits or spelled out".

## Context and problem statement

`loose(rerender=True)`, which `call.graders.numbers_from_inputs` and the claim checks in `evals`
read, licensed a spelled number only by the same spelled word in an input. A reply that wrote
"two" for an input's bare `2` was scored as inventing a figure, though the judge's rubric, given
the same reply, reads it as the input's number. The code and its English statement disagreed, and
the code was the stricter of the two.

Measured on one production classifier role over ten days: the grader failed it on four days, and
of the three failures checked, one was exactly this (the input printed `2`, the reply said "two");
the other two were real inventions, which this decision leaves failing.

## Decision drivers

- One law: the deterministic reader and the judge's statement must not disagree (ADR-0003).
- A license is a match on the value the reply claims. A word and a digit run that name the same
  small count claim the same value.
- Nothing with a marker crosses. "2%" licensing "two percent", or "2B" licensing "two", reads a
  magnitude into a word; that is a re-rendering (ADR-0027), and the law states re-renderings one
  by one rather than by analogy.

## Considered options

1. Leave the law as it is and fix each prompt to copy figures as written.
2. License a spelled number by any input digit run of the same value.
3. License a bare small whole number either way, in free prose only.

## Decision outcome

Option 3, in `numbers.loose`:

- The table is `SMALL_WORDS`: the single number words two to twenty. "zero" and "one" are not
  number words to the law (`NUMBER_WORDS` never matched them), and a compound such as
  "twenty-two" is still read word by word.
- A figure is bare when nothing sits against it: no letter or digit on either side, no sign or
  currency before it (`-`, `+`, `$`, ...), and after it no `%`, clock or fraction mark, decimal,
  hyphen, number or percent word, or spaced single letter (a unit). "2 rooms", "(2)" and "2." are
  bare. "2%", "2 percent", "-2", "$2", "Q2", "2B", "2 M", "2-day", "14:02", "2.0", "02",
  "two hundred" and "twenty-two" are not.
- With `rerender=True`, a bare spelled word in the reply is licensed by the same number printed
  bare in an input, and a bare digit run from 2 to 20 in the reply by the same number spelled bare
  in an input. Both sides must be bare.
- With `rerender=False` (the belts, `slots.belt`, `uncited`), figures are compared as written, as
  before: a belt over values code printed has no reason to spell them.

Option 1 fixes one prompt at a time and leaves the code stricter than its own statement. Option 2
licenses "two" from "2%" and "two" from the 2 in a date, which is the loose reading ADR-0038 removed
for substrings.

### Consequences

- Good: the grader and the judge's statement agree on a spelled small count.
- Good: every marker still blocks the license, so no magnitude, percentage or unit is read across.
- Bad: an input that prints a small bare count anywhere (a numbered list, a JSON field) now licenses
  its word in the reply, as the digit run was already licensed. The law has always been
  "an input rendered this value", not "this value in this place".

## More information

`tests/grounding/test_number_law.py` states the rule the slow way (clauses `6 ...`) and holds
`loose` equal to it on generated replies; `tests/grounding/test_numbers.py`
(`TestSmallWholeNumbersEitherWay`) pins both directions and each marker that blocks them.
