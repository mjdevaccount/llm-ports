---
status: accepted
date: 2026-12-11
---

# A ledger read has one budget across its requests

Decided in the release after 2.9.0. Builds on ADR-0043 and ADR-0071.

## Context and problem statement

`LangfuseUsageLedger` bounds each request (`timeout_s`, `max_retries`). Until ADR-0071 a read made
a fixed number of requests, so a consumer could reason about the worst case: `by_name` was three
requests, so three timeouts.

ADR-0071 lets a bucketed read halve its window when a page comes back full. The number of requests
is now data-dependent, up to `2^(MAX_SPLITS + 1) - 1` for one bucketed query. A consumer that put a
spend gate behind the ledger found this at once: its test of "one request per query" failed, and
it wrote its own `asyncio.timeout` around every read to get its old worst case back.

## Decision drivers

- A caller can state how long a read may take, whatever the read does inside.
- A read that ran out of time is unreadable, never the sum of the pages it happened to get.
- The bound is one argument, not a wrapper each consumer writes.

## Decision

1. **`LangfuseUsageLedger(read_budget_s=...)`** bounds one whole `by_name`, `by_day` or
   `last_call`, across every request it makes. None, the default, sets no bound.
2. **A read past its budget is unreadable** (None, or `LastCall(readable=False)`) and reported once
   as `USAGE_READ_FAILED` with `TimeoutError: read budget <n>s exceeded`.
3. **`timeout_s` and `max_retries` are unchanged** and still apply to each request.

## Considered options

- **Leave the bound to each consumer.** Every consumer that gates on the ledger needs it, and the
  one that wrote it had to learn the request count had changed from a failing test.
- **Lower `MAX_SPLITS`.** It trades the bound against the longest readable window; it does not let
  a caller say how long it is willing to wait.
- **A default budget.** Any number is wrong for some deployment, and a new default would turn
  reads that answer today into unreadable ones.

## Consequences

- A consumer that wrapped its reads in a timeout can pass `read_budget_s` and delete the wrapper.
- With no budget set, behaviour is exactly as in 2.9.0.
