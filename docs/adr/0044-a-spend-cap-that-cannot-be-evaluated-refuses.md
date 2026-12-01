---
status: accepted
date: 2026-12-01
---

# A spend cap that cannot be evaluated refuses

## Context and problem statement

A per-category call cap is judged against a count the consumer keeps in its own store
(`market.GateCache`). A per-category USD cap cannot be: what was spent comes from the tracing
backend's usage ledger (`ports.UsageLedger`, ADR-0043), and that ledger can be dark, behind, or
partly unpriced. Every one of those reads like spending less:

- An unreadable ledger has no rows, and no rows sum to $0.
- A ledger whose writer died (a tracer that stopped exporting, an emptied store) is readable and
  empty: the category is missing, which also sums to $0, while the consumer's own store shows it
  admitted calls all day.
- A sum that omits unpriced calls is a lower bound. Below the cap it proves nothing; at or over
  the cap it proves an overrun.
- A non-finite sum or cap compares False against everything, so `spent >= cap` never fires.

A cap evaluated against any of those reports "under budget" with a number it knows is not the
spend, which is worse than having no cap.

## Decision drivers

- A cap that cannot be evaluated must refuse, and say why, rather than pass.
- A ledger blip must not refuse every capped category for a whole cache window, nor read the
  ledger on every call while it lasts.
- The decision reads the consumer's admitted-call count as evidence, but the count itself, the
  window's boundaries and the refusal's handling stay the consumer's.

## Considered options

1. Leave the USD cap in each consumer beside its call counter.
2. A `SpendBook` in `market` that caches the ledger's per-name read and judges a cap to a named
   `SpendVerdict`, with `Gate.usd_cap` beside `call_cap`.

## Decision outcome

Option 2.

- `judge_spend(name, cap, spend)` is pure. Its outcomes are `under`, `under_lower_bound` (admitted;
  the cap is unenforceable, not met), `over` (refused, including a lower bound at or over the cap),
  and `unknown` (refused: an unreadable ledger, a non-finite sum, a cap that is not a finite
  non-negative amount).
- `SpendBook.spend(name, admitted=n)` caches a readable read for `ttl_s` (300 s) and remembers an
  unreadable one for `dark_ttl_s` (30 s). A name missing from a readable ledger while the consumer
  admitted `traffic_evidence` (5) or more calls for it re-reads once per `refetch_s` (60 s), then
  reads as unknown and emits `market_spend_dark`.
- `GateCache.check` stays ledger-free: `Gate.usd_cap` is carried, never judged there.

### Consequences

- A consumer's USD cap refuses on a dark ledger, an empty-while-traffic category and a non-finite
  value, each with an event it can count and page on.
- Below the cap with unpriced calls admits. A refusal there would turn every pricing delay into an
  outage; the consumer reports the cap as unenforceable instead.
- The admitted count's window and the ledger read's window must cover the same calls; the consumer
  chooses both.
