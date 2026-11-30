---
status: accepted
date: 2026-11-29
---

# A grounded verdict cites its evidence, or abstains

Amends one rule of ADR-0031 (`read_verdict`); changes nothing else in it.

## Context and problem statement

ADR-0031 holds a verdict to its evidence in one direction. A `contradicted` with no quote
abstains, and so does any verdict whose quote is not in the facts. A `supported` or `derived`
with an empty quote and no fact id was returned as `judged`.

A judge that answers `supported` to every claim and cites nothing therefore passed every case. A
small model under load does this: the label is the cheapest token sequence the grammar admits.
The claim-by-claim judge exists to stop a judge waving a reply through, and this was the one
place it still could.

## Decision drivers

- A pass must be as accountable as a fail: both point at a fact.
- Code never rules a claim ungrounded (ADR-0031). An abstention is not a ruling.
- A `contradiction` question's `consistent` asserts an absence, and no fact shows an absence.
- No new label, outcome or schema field.

## Considered options

1. Leave the rule; ask consumers to prompt for evidence.
2. Require evidence in the grammar (`minItems: 1` on `fact_ids` for a grounded label).
3. In `read_verdict`, on a `grounding` question, a `supported` or `derived` verdict with neither
   a quote nor a fact id abstains.

## Decision outcome

Option 3.

- The rule applies to a `grounding` question only. A `contradiction` question's `consistent`
  (read as `derived`) is judged with no evidence, as before.
- Either a quote or one fact id is evidence. A quote is still checked against the facts first.
- The outcome is `abstained`, so `aggregate` leaves the claim out of the case rule. A case whose
  material claims all abstained is `unjudgeable`, which is what a judge that cites nothing is.

Option 2 cannot be written in one schema: the requirement depends on the label, and the evidence
fields are written before the label by design. A conditional schema is outside what a
grammar-constrained server reliably converts. Option 1 leaves the pass unaccountable.

### Evidence

A test first: `tests/evals/test_claim_judge.py` holds a judge that answers `supported` with no
quote and no fact id to every claim. Before this change the case passed; after, it is
`unjudgeable`.

The effect on a real judge's agreement with a gold set has not been measured. The abstention rate
will rise by exactly the share of grounded verdicts that cited nothing, and a consumer should
read that share as the size of the problem this closes, then re-measure agreement
(`claims.agreement`) before relying on the judge's pass rate.

### Consequences

- Good: a judge cannot pass a case without pointing at a fact for each material grounding claim.
- Good: the share of evidence-free passes becomes visible as `outcome:abstained` in
  `CaseRuling.counts`.
- Bad: a judge that was right but did not cite now abstains, and a case can move from `pass` to
  `unjudgeable`. A claim pack that does not ask for the fact ids needs that line added.
- Neutral: a custom `ClaimJudge` that builds `ClaimVerdict` itself is unaffected; the rule lives
  in `read_verdict`.
