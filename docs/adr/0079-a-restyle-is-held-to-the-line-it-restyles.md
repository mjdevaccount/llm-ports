---
status: accepted
date: 2026-12-11
---

# A restyle is held to the line it restyles

Decided in the release after 2.13.0. Builds on ADR-0003 (the number law) and the re-ask loop of
`call.verified`.

## Context and problem statement

A common use of a small model is cosmetic: code renders a line from data, and the model is asked
to say it better. The rendered line is true by construction. The restyle is worth showing only if
it is still that line.

The library already has the pieces: the number law (`grounding.loose`) finds a number the source
does not hold, and `call.verified` re-asks in the same conversation with the checker's reason.
What a consumer still wrote by hand was the checker between them, and it made the same three
mistakes any hand-written one makes:

- A flat length limit. Once templates grew past it, most faithful restyles were refused for
  length alone. A limit must be reachable by the result it judges.
- A flat output-token limit below what the length limit allows. Replies were cut mid-sentence by
  the provider, and the verifier never saw them.
- Numbers checked, the relation between them not. "below the wall at 740" came back as "just shy
  of the wall at 740" and passed, because every numeral matched.

## Decision drivers

- One checker, usable as the `check` of `call.verified`.
- Limits that follow the template, so neither can sit inside the range of good replies.
- The reason for a refusal is data: a consumer counts how often each kind happens.
- What a claim is belongs to the consumer.

## Decision

1. **`grounding.restyle.problem(candidate, template, rules)`** returns the first `Reject` or None.
   The order is shape, number, name, claim.
2. **`Reject(kind, detail)`** with `kind` one of `empty`, `too_long`, `sentences`, `number`,
   `name`, `claim`. `detail` holds the offending number or name, the two lengths, or the dropped
   claims.
3. **`shape_limit(template, rules)`** is `max(floor, len(template) * slack + pad)`. `Rules`
   refuses `slack < 1` or `pad < 0`, so the limit is never under the template's own length.
4. **`token_ceiling(template, floor, rules)`** is `max(floor, shape_limit // chars_per_token +
   token_slack)`. `chars_per_token` is the fewest characters a token carries for the consumer's
   text; with it set right, every reply the length limit admits fits.
5. **Numbers** are the number law: by value, spelled numbers included, the template's own words
   licensing a spelled one.
6. **Names** are upper-case tokens (`Rules.names`, by default two to seven characters). One that is
   neither in the template nor in `Rules.safe_names` is refused. The safe set is the consumer's:
   the acronyms of its domain.
7. **Claims** are the consumer's: `Rules.dropped(template, restyle)` returns the names of what the
   restyle no longer asserts. None skips the check.
8. **`clean`** strips the quotes and spaces a model wraps a line in. `problem` applies it; a
   consumer applies it again to the accepted value.

## Consequences

- The call stays the consumer's: its role, its prompt, its log of each reject. The library does
  not add a `restyle` call, because `call.verified` with this checker is that call.
- Brevity is the sentence rule's job. The length limit bounds a runaway reply and nothing else.
- A consumer whose text tokenises longer than two characters a token can raise `chars_per_token`
  and send a lower ceiling. Setting it too high brings the cut replies back.

## Alternatives considered

- **Return a string reason.** A consumer then parses it to count kinds. `Reject` has `__str__` for
  the re-ask text.
- **Ship a default safe-name list.** Which acronyms are harmless depends on the domain; an empty
  default refuses more, which is the safe direction.
- **Ship a claim checker.** `grounding.claims` judges comparisons over a fact book; a restyle of
  free text has no fact book. The callback lets a consumer use either.
