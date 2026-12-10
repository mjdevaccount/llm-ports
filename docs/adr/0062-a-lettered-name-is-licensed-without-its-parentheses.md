---
status: accepted
date: 2026-12-10
---

# A lettered name is licensed without its parentheses

Decided in 2.4.0. Amends ADR-0027 (a scale is a second claim) for one shape: a digit run followed
by one letter in parentheses is a name, and the same run with the parentheses dropped is that
name, not a magnitude. The judge's statement of the law (`law_text`) is unchanged.

## Context and problem statement

Names such as "401(k)", "403(b)" and "section 10(b)" are a digit run and one letter in
parentheses. A reply often writes them with the parentheses dropped: "401k", "401K", or a slug
such as `401k_rollover`. Under `loose(rerender=True)` the glued letter reads as a scale (ADR-0027),
so "401k" claims 401 thousand; the run 401 stands (an input printed it), the scale is a second
claim no input licensed, and the figure was named as invented.

Measured on one production classifier role: of the grader's failures over ten days, one was
exactly this (the input wrote "401(k)", the reply's tags held "401k"). The reply invented nothing.

The same input also leaked the other way: "5(k)" was a bare figure to ADR-0058 (an opening
parenthesis was not in the after-set), so an input's "5(k)" licensed a reply's "five".

## Decision drivers

- One law: a reply that copies a name from its input invents no figure (ADR-0003).
- A license is narrow: the name licenses its own run with its own letter, nothing else. "401M",
  "402k" and "401 thousand" stay named.
- A name is not a count: no part of "5(k)" is a bare small number for ADR-0058.

## Considered options

1. Leave it, and ask each prompt to copy names with their parentheses.
2. Treat any run glued to a lower-case `k` as a name, not a scale.
3. License a run glued to one scale letter when an input writes that run with the same letter in
   parentheses, and make an opening parenthesis end a bare figure.

## Decision outcome

Option 3, in `numbers.loose`:

- `_lettered` collects `(run, letter)` for each run an input writes directly followed by one
  letter in parentheses; the letter is compared lower-cased, so "401(k)" licenses "401k" and
  "401K", and "403(b)" licenses "403B".
- With `rerender=True`, a run licensed as it stands and glued to one scale letter is licensed
  when `(run, letter)` is in that set. A scale word ("401 thousand"), another letter ("401M") and
  another run ("402k") are refused as before.
- `_NOT_AFTER` gains `(`: "5(k)" is not bare, so it licenses no spelled number and is licensed by
  none.
- With `rerender=False` nothing changes: a belt reads no scale, so "401k" was already the run 401.

Option 1 fixes one prompt at a time. Option 2 throws away "3k" as a magnitude, which the law
reads and licenses by value (ADR-0027).

### Consequences

- Good: a copied name with its parentheses dropped is no invention.
- Good: the license is exact on both the run and the letter, so no magnitude is read across.
- Bad: an input that writes "20(M)" for any reason now licenses "20M" in the reply. A parenthesised
  single letter after a run is rare enough outside a name that this is accepted.

## More information

`tests/grounding/test_number_law.py` states the rule the slow way (clauses `7 ...`, and the
generated replies drop a prompt name's parentheses) and holds `loose` equal to it;
`tests/grounding/test_numbers.py` (`test_a_lettered_name_is_licensed_without_its_parentheses`)
pins each direction.
