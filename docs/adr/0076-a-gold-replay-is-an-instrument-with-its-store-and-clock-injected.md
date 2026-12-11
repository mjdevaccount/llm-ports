---
status: accepted
date: 2026-12-11
---

# A gold replay is an instrument with its store and clock injected

Decided in the release after 2.12.0. Builds on ADR-0042.

## Context and problem statement

ADR-0042 put the arithmetic of a gold replay in the library: `calibration.score_replay` scores a
complete replay and never a subset, and `evidence` reads a stored score as evidence about the
configuration that is running now.

Everything around that arithmetic stayed in the one consumer that runs a replay: which cases are
still due, when a failed case stops being retried, when a window is complete, when a second score
of the same window is a new row and when it is the same state, and how several judges share one
gold. None of it names that consumer's domain. It is about 220 lines, and a second consumer that
wanted a replay would have had to write them again and would likely get the edges differently:

- a case that failed once is retried, and one that failed three times is a hole the score
  reports, not a key dispatched forever;
- an abstention settles a case and stays out of the agreement;
- a window is scored the moment its last case settles, and a scheduled job that scores it again
  writes nothing.

## Decision drivers

- The library holds no database, no schedule and no model. A replay needs all three.
- A consumer's stored rows keep their shape. A replay that already has history is not migrated.
- One gold can grade several judges, and their numbers compare judges only if the cases and the
  scoring are the same.

## Decision

1. **`evals.regold.Instrument`** is one judge graded by the gold: a name, the kind its scored
   windows are stored under, a work-key prefix, and three callables (its configuration identity,
   its judge call, its model). `family` restricts it to the cases of one gold family.
2. **`evals.regold.Store`** is a four-method protocol: case rows by work key for a configuration
   since a time, append a case, the newest run (optionally the newest measured one), append a run.
   A write is durable when it returns. The library ships no implementation.
3. **`evals.regold.Replay`** takes the instruments, the cases, the window function, the reference
   name and an `is_open` predicate, and provides `due`, `run_one`, `score_if_complete`,
   `measure_one`, `measure`, `board_one` and `board`. Every method takes the store and `now`; the
   replay reads no clock.
4. **Rows are mappings.** A case row is read for `verdict`, `attempts` and `recording`; a run row
   for `id`, `params` and `metrics`. A typed row would force every store to translate rows it
   already has.
5. **The stored parameters are the window's identity.** `Replay.params` builds them (default
   `config_sha`, `window`, `model`), and `same_state` compares all of them and the metrics. A
   consumer with history under other key names passes its own builder.
6. **`metrics`** returns `ReplayScore.as_dict()` plus the reference, the summed claim counts and,
   for a measured score over cases that carry a family, each family scored on its own. `extra`
   adds a consumer's own counters at every level. The counts come first and the verdict after
   what was added, the key order the first consumer's stored rows already have, so its
   byte-for-byte pin against its pre-move code still holds.
7. **`score_if_complete` never raises.** The case row is already kept when it runs, so a failed
   score is logged at WARNING on `llm_ports.evals.regold` and returned as not landed. `measure`
   is the retry.
8. `window_start(now, tz=, weekday=, hour=)` is the weekly window most replays want. `tz` is the
   caller's `tzinfo`, never a zone name: a name needs a time zone database the host may not have
   (Windows has none without the `tzdata` package). A consumer
   with another cadence passes another function.

## Consequences

- The consumer keeps the schedule, the market-hours predicate, the repositories behind the store,
  the judges and its gold file. It deletes the replay logic.
- A second instrument with the name of a metrics key (`claims`) replaces that key at the top
  level of `measure`'s result. That is the existing consumer's shape and is kept; the stored run
  of each instrument is unaffected, because `measure_one` stores each on its own.
- `same_state` now compares every stored parameter where the consumer's copy compared two of
  three. A model change with an unchanged configuration identity writes a new run. An identity
  that does not cover the model is the defect in that case, and the new row makes it visible.
- What fails without a signal: a store whose `append_run` raises inside `score_if_complete`. It
  lands in the WARNING log line and in `run_one`'s `scored["landed"] is False`. The consumer's
  watch is on the stored run's age under the current configuration, which is outside this module.

## Alternatives considered

- **Pure functions only, the loop left with the consumer.** The loop is where the edges are
  (retry, completion, one row per state). Moving only `settled` and `same_state` would leave the
  part most likely to be rewritten wrongly.
- **A store base class with SQL.** The library's `sql` extra holds ledgers it defines the tables
  for. This replay's tables predate it and belong to the consumer. Rejected for now; a shipped
  store is a later ADR if a second consumer starts from nothing.
- **Dataclass rows.** See decision 4.
