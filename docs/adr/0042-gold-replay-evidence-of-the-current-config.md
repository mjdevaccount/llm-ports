---
status: accepted
date: 2026-12-01
---

# A gold replay is evidence only about the configuration it measured

## Context and problem statement

`evals.calibration.trust` decides a judge's trust from label pairs. In practice, the pairs come from live verdicts that nothing re-judges, and they record no judge configuration. A change to the judge's model, rubric or rules never moves the number: the old configuration's agreement is carried over to the new one.

The alternative is a labelled gold set whose cases are self-contained (input and output on file). That gold set is replayed through the judge in service on a schedule. Each replay is scored case by case against the gold labels, and the score is stored with the configuration identity it was taken under.

Three rules made that instrument trustworthy:

- **A replay is scored only when complete.** A missing case, or a case that could not run, makes the replay `could_not_run`. It is never a kappa over the subset that happened to finish.
- **An unanswered case is never a fail.** An abstention settles the case but stays out of the kappa, and it is reported as coverage.
- **A stored score is evidence only about the configuration it measured.** Any other configuration's score reads stale, and trust fails closed until the current configuration is measured.

## Decision drivers

- Trust must not survive a change to the judge it describes.
- A partial replay must not look like a measurement.
- The store and the schedule belong to the consumer. The library takes plain mappings and an opaque configuration identity.

## Considered options

1. Leave the replay instrument to consumers. Each one re-derives the three rules, and the first to forget one ships a judge trusted on someone else's measurement.
2. A full replay runner in the library, covering scheduling, storage and retries. That ties the library to a store and a clock, against its pure-core rule.
3. Three pure pieces in `evals.calibration`:
   - `score_replay`: the scoring rules;
   - `evidence`: reads a stored score against the live identity;
   - `trust_from_evidence`: `Floors` applied, failing closed.

## Decision outcome

Option 3.

- `score_replay(verdicts, gold, abstained=)` returns a `ReplayScore` with an `as_dict()` for storage.
- `evidence(measured, measured_under=, current=, error=)` returns an `Evidence` whose state is `current`, `stale`, `none` or `unreadable`. A malformed stored score (a field absent, out of range, or an interval upside down) is `unreadable`, never a number. The identity is any value `==` compares, such as a `(fingerprint, model)` tuple; an identity with an unknown part (`None` or an empty string) is unknown, so two unknown fingerprints never match each other.
- `trust_from_evidence(ev, floors)` is trusted only on `current` evidence that clears every floor.

### Consequences

- Good: a consumer gets the three rules by construction, and its own store, window and retry policy stay its own.
- Good: the stored mapping round-trips through `evidence`, so a score written by one process is read by another without a shared type.
- Neutral: reason strings are the library's; a consumer that must keep its own wording builds it from the counts.
