---
status: accepted
date: 2026-12-11
---

# A pooled kappa names its references, and untrusted has three states

Decided in the release after 2.17.0. Builds on `evals.calibration.trust`, `Floors.standing`
(ADR-0074), `evidence` (ADR-0042) and `evals.labels.by_labeller` / `by_grader` (ADR-0082).

## Context and problem statement

A judge's agreement is often measured against more than one reference: a human on some replies,
a declared stronger model on replies no human labelled. `trust` takes one flat list of pairs, so
a consumer pooled them by hand and kept its own count per reference to word the result. `trust`
has a `reference` noun for the line, and no record of who gave how many pairs.

`Trust.trusted` is a boolean. An untrusted judge is one of three things, and each asks something
different of its owner: more labels, a different judge, or a measurement that does not exist yet.
`Floors.standing` separates the first two. A consumer whose judge is decided by a stored replay
added the third by hand and combined all of them in its own property.

`by_labeller` and `by_grader` return maps that a consumer stores as JSON beside a run. Reading
them back was hand-written per consumer: lists for tuples, and a filter so a stored record cannot
name its own reference graders.

## Decision

- **`calibration.pool(sources)`** takes `(reference name, pairs)` in order and returns a `Pool`:
  the pairs, and `(name, count)` for each reference that gave at least one. `Pool.said` is the
  breakdown as one phrase.
- **`calibration.state(trusted, agreement, floors, *, measured=None)`** returns `trusted`,
  `pending`, `rejected` or `unknown`. `measured` is the `Evidence.state` of the replay that
  decides, when one does: anything but `CURRENT` is `unknown`, ahead of the agreement.
- **`labels.read_by_labeller(raw)`** and **`labels.read_by_grader(raw, graders)`** read the two
  maps back from a stored record. A malformed value is dropped. A grader the reader did not
  declare is dropped.

## Consequences

- A line reporting a pooled kappa can name its references from the pool it was computed on.
- `trust` is unchanged and still takes a flat list: `trust(pool(...).pairs, ...)`.
- The words for each state, the names of the references, and where the record is stored stay
  with the consumer.

## Alternatives considered

- **A `state` property on `Trust`.** Rejected: the floors are not on `Trust`, and a replay's
  evidence state is not either. A consumer with its own verdict type could not call it.
- **`trust` accepts named sources.** Rejected: its pairs argument is used by every caller, and
  a second shape for it would split them. The pool is one step before it.
- **`read_by_grader` reads every grader.** Rejected: the stored record is written by a job, and
  which labellers count as a reference is a declaration the reader owns.
