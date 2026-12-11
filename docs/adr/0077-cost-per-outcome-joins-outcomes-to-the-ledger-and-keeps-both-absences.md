---
status: accepted
date: 2026-12-11
---

# Cost per outcome joins outcomes to the ledger and keeps both absences

Decided in the release after 2.12.0. Builds on ADR-0043.

## Context and problem statement

ADR-0043 made a ledger read honest about spend: unreadable is None, unpriced is counted. Spend per
call name is still not the question an owner asks. The question is what one kept result cost, and
that needs a second record the library does not hold: how many runs each call name made and how
many were kept.

The one consumer that computes it wrote the join itself, with three refusals that are the value
of the number:

- A name that ran and that the ledger never saw costs None, not $0. On one estate the container
  that ran most of the work had no tracing configured, and dividing its absent cost by its
  accepted runs priced the busiest half of the work at $0.0000 per result.
- A name with no accepted runs has a cost and no cost per result. Not zero, not infinity.
- A name with unpriced calls has an understated sum, and says so.

Those rules are about a ledger and a count. They name nothing of the consumer.

## Decision drivers

- The join is keyed on the call name, the same string on both sides by construction. No mapping
  table, because a mapping table drifts.
- Money is not the only cost. A local model call costs $0 and holds a GPU for a minute; a ranking
  on dollars alone calls local work free.
- A total over a partly instrumented estate must say so.

## Decision

1. **`usage_ledger.Outcome`** is the consumer's record for one name: `runs`, `accepted`, and
   `compute_seconds` (None when not recorded).
2. **`usage_ledger.cost_per_outcome(outcomes, usage)`** returns one `OutcomeCost` per name on
   either side. `usage` is the ledger's `NameUsage` list, or None for an unreadable ledger.
3. **Both absences are rows.** A name that ran with no ledger usage has `usage` None. A name the
   ledger saw with no outcome has `outcome` None. The ledger's unnamed calls are a row with name
   None, so their spend is in the total.
4. **Rates divide by accepted runs and are None otherwise.** `usd_per_accepted` needs both sides
   and at least one accepted run; `compute_seconds_per_accepted` needs an outcome and one
   accepted run.
5. **`cost_understated`** is true when the name's usage has unpriced calls.
6. **`outcome_totals(rows, ledger_readable=)`** sums only measured values and returns the counts
   of what it left out, the names that ran without a known cost, and `complete`.
7. Rows sort largest first by compute seconds and then cost. An unknown sorts as zero and still
   reads None.
8. No rounding. A consumer rounds for display.

## Consequences

- The consumer keeps its outcome query, its own extra columns (abstained, errored) and the words
  that tell its owner why a cost is missing. It deletes the join and the totals.
- A consumer whose outcome names differ from its ledger names gets two rows per call, one with
  each absence. That is the correct reading of a drifted name and it is visible on the board.

## Alternatives considered

- **Return plain mappings.** The consumer's board is a mapping, but its keys are its own. Typed
  rows keep the rules on properties and leave the wire shape with the consumer.
- **Treat an unreadable ledger as an error.** A board that fails when tracing is down hides the
  outcome half, which was read. None on the cost side is the reported state.
