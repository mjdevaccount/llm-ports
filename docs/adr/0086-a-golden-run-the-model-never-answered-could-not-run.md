---
status: accepted
date: 2026-12-11
---

# A golden run the model never answered could not run

Decided in the release after 2.17.0. Builds on `evals.golden.fire_pack` and the outcome
vocabulary (ADR-0020).

## Context and problem statement

`fire_pack` fires a pack's golden set and grades it. `GoldenRun.status` was `could_not_run` only
when nothing was fired. With the model server down, or the call gate refusing, every item came
back unanswered, every row failed every grader, and the run read `ran` with `rows_failed` equal
to the item count. A caller that turns the board into a verdict then recorded a failed prompt.
The prompt was never asked.

One consumer already refused this in its own wrapper: a single unanswered item made its run
`could_not_run`. Its test for "unanswered" read the generator's recorded attempts, which a
caller that does not record attempts cannot use.

## Decision

- **`golden.UNANSWERED`** is `{"gated", "unavailable"}`: the outcomes of a call the model never
  answered. **`golden.unanswered(outs)`** returns the fired results holding one.
- **`fire_pack` returns `could_not_run` when any item is unanswered.** The reason counts them
  and quotes the first one's outcome and reason. `outs` is kept on the run; `board` is None and
  `rows` is empty.

`request_fault`, `truncated`, `invalid` and `refused` are graded as before. Each is what this
prompt got back: a request the server rejected for its size or shape is the prompt's own.

## Consequences

- A caller reading `status` no longer records an outage as a failing prompt. A caller that read
  only `board` now finds None on such a run, where it found a board with every row failed.
- One unanswered item is enough. A pass rate over the items that did answer would be a rate over
  a subset of the golden set, chosen by the outage.
- `fire` and `grade` are unchanged: a caller composing them still gets a board that names the
  outage on each row.

## Alternatives considered

- **Read the recorded attempts, as the consumer did.** Rejected: `generator_for` may return a
  generator that records nothing, and the outcome already says whether the model answered.
- **A threshold of unanswered items.** Rejected: any threshold grades a subset.
- **Count `request_fault` as unanswered.** Rejected: it blames the request, and the request is
  the prompt under evaluation.
