---
status: accepted
date: 2026-12-11
---

# A review queue is topped up, and a judge is read by model

Decided in the release after 2.15.0. Builds on ADR-0010 (labelled examples, the review-queue draw).

## Context and problem statement

`evals.labels` has the draw (which unlabelled replies a human should see next) and the port a
review surface implements (`LabelQueue`). `learn.examples.pairs` gives one topic's `(measured,
reference)` pairs. A consumer running a nightly label job had to write four more things by hand,
and none of them is about its domain:

- **How much to queue.** A draw that takes the topic's whole gap every night grows a backlog
  nobody is working. The job reads what the queue holds and adds only up to a fixed number
  pending. It also must not read candidates at all when there is no room: that read is the
  expensive call.
- **One judge model's record.** A judge label's `by` is the model that gave it. Whether that model
  can be trusted is a question about all its labels, so its pairs are pooled over every topic.
  A label with no `by` belongs to no model.
- **A stronger model standing in for the human.** Human labels are few. A consumer may declare
  that some model's offline labels count as a reference. Then a reply with both a human label and
  such a grade must count once, under the human.
- **A label given is a label held.** The surface a person labels in keeps its own record of each
  label the store accepted. Read back against the store, a missing one is a lost label.

## Decision drivers

- The pair statistics stay `learn.examples.pairs`; nothing here counts or samples on its own.
- `learn` is frozen (its docstring says why), so the new code lives in `evals.labels`.
- Which graders count, the backlog, and where candidates come from are the consumer's.

## Decision

1. **`room(held, cov, backlog=)`** returns how many replies a topic's queue may take: the backlog
   less the pending replies, and 0 when the queue could not be read or the topic is covered.
2. **`top_up(queue, name, cov, read, backlog=, skip=)`** reads the queue, awaits `read` only when
   there is room, draws with `draw`, and enqueues. It returns `TopUp(queued, reason)`. A queue or
   candidate read that failed and a failed write are a `reason`; a full queue, a covered topic and
   an empty draw are `ok` with nothing queued.
3. **`by_labeller(examples)`** returns each `measured` labeller's pairs against the reference,
   pooled over every topic.
4. **`by_grader(examples, graders)`** returns, per `measured` labeller and per declared grader,
   the pairs on replies no `outranked_by` source labelled. A `graded` label by anyone outside
   `graders` is never a reference.
5. **`lost(given, examples)`** returns the `(topic, subject)` pairs reported given that the
   examples hold no `source` label for.

## Consequences

- The consumer keeps its job: which topics exist, the ledger row each run lands, its verdict
  (`ok`, `degraded`, `could_not_run`), its gauges, and the trust decision it makes from the pairs.
- `top_up` lets an exception from `read` through. The consumer already treats one topic's failure
  as that topic's error, and a library that swallowed it would hide the type.
- The pairs are tuples. A consumer that stores them as JSON shapes them.

## Alternatives considered

- **Put `by_labeller` in `learn.examples` beside `pairs`.** `learn` takes bug fixes only.
- **Have `top_up` take the candidates instead of a `read` callable.** The caller would then read
  candidates for every topic, full queues included, or repeat the room check itself.
- **Return the lost labels from the store adapter.** The surface's record is not the store's to
  know; the comparison needs both and belongs to neither.
