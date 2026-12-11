---
status: accepted
date: 2026-12-11
---

# A rubric is measured item by item and pooled

Decided in the release after 2.14.0. Builds on ADR-0010 (labelled examples and agreement).

## Context and problem statement

`evals.calibration` measures a judge that returns one verdict per reply. Some judges fill in a
rubric: a fixed list of items, each answered yes, no, or left undecided. A human answers the same
items for some subjects, and the question is the same one: does the judge agree with the human?

A consumer with such a judge wrote the measurement by hand, on `learn.examples.agreement`. The
part it had to work out is not about its domain:

- **An undecided answer is not a disagreement.** Counting "unclear" against "yes" as a miss
  punishes the judge for the honest refusal. It makes no pair.
- **Abstention still has to be seen.** A judge that answers what the human says cannot be answered
  has high agreement on the few pairs left. The share of rows where both sides agree an item can
  be decided shows it.
- **One number for the judge needs a pool**, and the pool must count a subject once per item.
- **Not every item measures the judge.** An item a program fills in sits in the same rubric; it
  measures the program and must stay out of the judge's pool.

## Decision drivers

- The statistics stay `learn.examples.Agreement`: kappa with its interval, AC1, n.
- The floors a pooled agreement is held to stay where they are (`calibration.Floors`).
- Item names, the pooled topic and which items a program fills in are the consumer's.

## Decision

1. **`evals.rubric.Rubric`** names the pooled topic, the items, the `unpooled` items, the decided
   answers (default yes and no) and the positive one. An item's topic is `f"{pool}:{item}"`.
2. **`Answers`** is one subject: its measured answers, its reference answers, and who gave each.
3. **`examples(rubric, rows)`** returns the labelled examples and each item's `Abstained` counts.
   A row and item both sides decided gives two examples on the item's topic. A pooled item gives
   the same two on the pool's topic under the subject `f"{subject}/{item}"`.
4. **`measure(rubric, rows)`** returns `Measured`: each item's `Agreement` (None when the reference
   decided none), its abstentions, `decidable` (the share of rows where both sides decided or
   neither did), whether it is pooled, and the pooled `Agreement`.
5. **Answers are compared trimmed and in lower case.** A missing item, None, or any answer outside
   `decided` is an abstention.

## Consequences

- The consumer keeps its loop: where the rows come from, the gate its pooled agreement is held to,
  the ledger row, and how old a row may be before it stops counting.
- `Measured` holds values, not a wire shape. A consumer that publishes the reading shapes it.
- The module lives in `evals`, which reads `learn`. `learn` itself takes no new code (its
  docstring says why).

## Alternatives considered

- **Treat undecided as a third class and use a multi-class kappa.** It answers a different
  question, how well two raters sort into three bins, and hides the one asked: where both
  decided, do they agree.
- **Pool by subject.** One pair per subject needs a rule for collapsing six answers into one;
  any such rule is a second rubric.
