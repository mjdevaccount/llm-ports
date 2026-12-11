---
status: accepted
date: 2026-12-11
---

# A full bucketed ledger page is read in halves, not refused

Decided in the release after 2.8.0. Builds on ADR-0043.

## Context and problem statement

`LangfuseUsageLedger` asks Metrics v2 for one page per read and refuses a page that reached
`row_limit` (1000, the API's maximum), because a full page may be a cut one and a cut page is a
wrong sum (ADR-0043). The API has no cursor.

`by_name` groups by name, model and hour, and gap-fill rows count against the limit. The row count
therefore grows with the window. On one consumer the same read answered at 144 hours and was
refused at 160, every time, with `usage_read_truncated`: its week view showed "ledger unavailable"
while the ledger was up. The refusal was correct and the read was still broken, because nothing
could make that window readable.

## Decision drivers

- A sum is never built from a page that may have been cut.
- A longer window is a read the ledger can answer, not a failure the caller has to route around.
- No bucket is counted twice.
- The number of requests one read can make is bounded.

## Decision

1. **A bucketed page that reached the limit is read again as two halves of its window**
   (`fetch_buckets`). `by_name`, `by_day` and `last_call` read through it.
2. **The cut is a UTC bucket boundary**: the one at or before the middle of the window, else the
   next one. Every bucket then lies in one half only, and the halves' rows are concatenated.
3. **The first half ends one millisecond before the cut.** Metrics v2 filters the window with `>=`
   and `<=` on a millisecond clock, so a shared instant would be counted in both halves.
4. **Halving stops after `MAX_SPLITS` (6) levels, or when the window holds no boundary to cut on.**
   A page still full then is unreadable and reported once as `USAGE_TRUNCATED`, as before.
5. **A half that cannot be read makes the whole read unreadable.** The older half is read first,
   and the newer one is not asked for after a failure.
6. **A full page with no time bucket is still refused.** Its row count does not depend on the
   window, so a narrower window cannot shrink it, and its rows are not additive across halves.

## Considered options

- **Ask for coarser buckets on long windows.** `last_ts` would lose its hour resolution exactly
  where the window is long, and a wide enough deployment fills a day-bucketed page too.
- **Drop the time bucket from `by_name` and read `last_ts` separately.** Two reads that can
  disagree about one window, and the second has the same limit.
- **Leave it and have each caller shorten its window.** Every caller repeats the same loop, and
  the limit depends on how many names and models the deployment has, which no caller knows.

## Consequences

- A read that fits one page makes the same single request as before.
- A long window costs up to `2^(MAX_SPLITS + 1) - 1` requests in the worst case; a window twice the
  size of what one page holds costs three.
- The error and priced-call reads of `by_name` are unbucketed and unchanged. A deployment with more
  than 1000 names is still unreadable there.
- `LangfuseUsageLedger` gains `fetch_buckets`; the module gains `MAX_SPLITS`.
