---
status: accepted
date: 2026-12-11
---

# Floors say when a judge is ruled out, and trust names its reference

Decided in the release after 2.10.0. Builds on ADR-0012.

## Context and problem statement

`Floors.clears` answers one question: does this agreement meet every floor. A judge that does not
clear is "untrusted", and that one word covers two different states.

One judge has 12 graded pairs. Nothing is known; more grades settle it. Another has 54 pairs at
kappa 0.11 with a 95% interval of [-0.02, 0.24] against a floor of 0.6. Its own measurement
excludes the floor. A consumer that reported both as "calibration pending" sent its owner to grade
replies for three weeks that could not move the second judge. That consumer then wrote the
distinction itself, beside the floors rather than in them.

Second: `trust` words every pair as a human's ("human-labelled replies", "human-good replies").
The same consumer pools a human's grades with a model's reference grades, and rewrote the returned
line with string replacement so it would not credit a human with a grade a model gave. A string
replacement over another package's wording breaks without a test failing when the wording changes.

## Decision drivers

- The rule that reads the floors is in one place, the floors.
- "More grades can help" and "more grades are not expected to help" are different instructions to
  the person who grades.
- A line of evidence names its reference correctly at the source.

## Decision

1. **`Floors.standing(agreement)`** returns `clears`, `open` or `ruled_out` (`Standing`).
   - `clears`: every floor met, exactly `Floors.clears`.
   - `ruled_out`: at least `min_labelled` pairs and the interval's upper end under `min_kappa`.
   - `open`: everything else.
2. An undefined upper end is never `ruled_out`. One-sided labels measured no agreement, so there
   is nothing to rule with.
3. The upper end equal to the floor is `open`. The floor is the least value that clears.
4. **`trust(..., reference="human")`** sets the noun `why` uses for the second label of each
   pair. The default keeps every existing line.
5. `Trust.human_good` keeps its name. It counts pairs whose second label is good, whatever the
   reference is called; renaming a field is a major release for a wording fix.

## Consequences

- A consumer's four-state verdict (trusted, pending, rejected, unknown) reads `standing` and its
  own evidence state. It restates no floor.
- `ruled_out` is a statement of the interval, not a proof. At a 95% interval about one judge in
  forty with a true kappa at the floor reads `ruled_out`. The exit is a new judge config, measured
  again, not a softer floor.
- `standing` does not read the seeded-bad replay. `trust` still decides whether verdicts may act;
  `standing` only says what more grades can do.

## Alternatives considered

- **A `state` field on `Trust`.** `Trust` also carries the seeded-bad result, and a judge can
  clear every floor and still be untrusted because the replay was blind. One field would have to
  mean both. Rejected: the floors' reading stays on `Floors`.
- **A neutral wording with no noun ("graded replies").** Loses the information in the default
  case, where the reference is a human and the line should say so.
