---
status: accepted
date: 2026-12-10
---

# A material claim past the cap leaves the case unjudgeable

Amends ADR-0031 for one case: a material claim that falls past the claim cap was never asked, so
the case it belongs to is not passed on the claims that were.

## Context and problem statement

`claim_judge.grade` asks the judge about one claim at a time, material claims first, up to a cap
(`CLAIM_CAP`, 24). ADR-0031 skips an immaterial claim "since it cannot move the case". The cap
reused that outcome: every claim past it, material or not, was `skipped`, and `aggregate` leaves a
skipped claim out of the case rule.

A material claim can move the case. A reply with more material claims than the cap was therefore
ruled on its first 24 and passed, whatever the rest said: an invented figure in the 25th material
sentence was never read by anyone and the case was `pass`.

## Decision drivers

- A pass means every material claim was settled by code or ruled by the judge (ADR-0029).
- A claim nobody ruled is not a claim that failed: the case must not go `fail` on it either.
- The cap stays. It bounds the calls one case can cost.

## Considered options

1. Raise or remove the cap.
2. Keep `skipped`, and make `aggregate` read a skipped material claim as unjudged.
3. Give a material claim past the cap the outcome `could_not_run`.

## Decision outcome

Option 3. In `grade`, a claim past the cap is `could_not_run` when it is material and `skipped`
when it is not, with the reason "past the cap of N claims" either way. `aggregate` is unchanged:
it already reads a material `could_not_run` as `unjudgeable`, and a failing claim elsewhere still
makes the case `fail`.

Option 1 moves the hole to the new cap, or removes the bound. Option 2 gives `skipped` two
meanings, and `aggregate` is called by code that builds its own verdicts.

### Consequences

- Good: a case passes only when every material claim was ruled.
- Good: the count of cases the cap cut short is visible, as `outcome:could_not_run` with the cap in
  the reason, where it was hidden inside `outcome:skipped`.
- Bad: a long reply that passed on its first claims is now `unjudgeable`. A consumer that sees this
  often has a cap too low for the role, or a materiality map that marks too much.
- Neutral: a consumer that reads `could_not_run` as "the judge failed" now also sees the cap
  there. The reason tells them apart.

## More information

`tests/evals/test_claim_judge.py` (`test_a_material_claim_past_the_cap_never_passes_the_case`)
pins each direction: within the cap the case passes, past it the case is `unjudgeable`, a failing
claim still makes it `fail`, and an immaterial claim past the cap is still `skipped`.
