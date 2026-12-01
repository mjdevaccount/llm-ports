---
status: accepted
date: 2026-12-01
---

# A usage-ledger read that could not be read is never a zero

## Context and problem statement

A spend cap is only as good as the read of what was spent. The calls a tracing backend recorded
can be read back through its metrics endpoint as sums per (name, model, time bucket), and every
way that read goes wrong tends to look like spending less:

- A read that failed, timed out or was refused returns nothing, and nothing summed is $0.
- The endpoint caps rows (Langfuse Metrics v2: `config.row_limit`, default 100, max 1000), and
  gap-filled empty buckets count against the cap. A capped answer is a partial sum that reads
  under budget.
- A cost sum hides unpriced calls: 777 calls of which 3 were priced sum positive and look priced.
- A token side the backend never returned reads as 0 tokens.

The Langfuse SDK's request defaults also widen the blast radius quietly: 60 s per request and two
retries on 5xx/408/409/429, so one slow backend can hold a caller for minutes.

## Decision drivers

- Unreadable must be distinguishable from "no calls" at the type level.
- The SDK raises on every failure (each non-2xx, a non-JSON body) and lets a pydantic rejection of
  the body escape; the adapter must catch all of them, read at the pinned SDK source, not its docs.
- The request budget is the caller's decision, never an SDK default.
- The folds are vendor-free so another backend's adapter reuses them.

## Considered options

1. Leave the read in each consumer, over raw HTTP.
2. A `UsageLedger` port, vendor-free folds in `observability.usage_ledger`, and a Langfuse adapter
   over the SDK's `metrics.metrics` call.

## Decision outcome

Option 2.

- `ports.UsageLedger`: `by_name(hours)`, `by_day(days)`, `last_call(hours)`. Unreadable is `None`
  (or `LastCall(readable=False)`); `[]` means read and empty.
- `observability.usage_ledger`: `full_page` (a page at the cap is unreadable), `priced_cells` (the
  max count over a cell's cost keys, a lower bound on its priced calls), `rollup_names` /
  `rollup_days` (unpriced per (name, model) cell; a day slice gets min(slice, cell unpriced), an
  upper bound; a failed priced read makes every call unpriced; zero-token cells counted; an
  unreported side None).
- `adapters.langfuse.ledger.LangfuseUsageLedger`: every exception from the SDK call is
  `USAGE_READ_FAILED` and unreadable; `timeout_s` (default 10) and `max_retries` (default 0) ride
  on every request's `request_options`; gap-fill rows are dropped after the cap check.

### Consequences

- A cap gate fed by the port refuses on `None` instead of passing on "$0".
- One failed read of a multi-read answer (sums, error counts) makes the whole answer unreadable;
  only the priced read degrades instead, toward "unpriced", the side that fails closed.
- Metrics v2 only: servers that serve Metrics v1 alone are out of scope.
- A non-finite value (cost, count, tokens, latency) makes the read unreadable: no sum holds it, and a
  `nan` cost compares False against every cap. `LedgerRow` refuses one at construction.
