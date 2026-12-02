---
status: accepted
date: 2026-12-01
---

# An extracted item is kept only when its quote is verbatim and its value is in the quote

## Context and problem statement

An extractor asks a model to read a document and return items: a figure and the sentence that
states it. The model's figure is the one thing that must not be trusted (ADR-0004): it can copy a
digit wrong, round, or state a figure the document never gave. Asking for the sentence too gives a
check that needs no second model: the sentence must be in the document, and the figure must be in
the sentence.

Consumers wrote that check inline, each with its own whitespace handling and its own idea of "the
figure is in the sentence" (text match, which misses "7,475" against 7475), and each dropped a
refused item without saying why, so a model that stopped quoting looked like a document with
nothing in it.

## Decision drivers

- No model in the check; pure and deterministic.
- "Verbatim" is the model's characters against the source's: whitespace may differ, nothing else.
- A figure is compared by value (`numbers.canon`, ADR-0003), never as text.
- Every refused item is counted by name, so the refusal rate is visible.
- The consumer's own checks (who said it, which words, what it maps to) add names to the same count.

## Considered options

1. Leave the check in each extractor.
2. `grounding.quotes`: `quote_abstain` (the two checks, returning a named abstain or None) and
   `keep_grounded` (runs a consumer's check over the items, keeps the grounded ones, counts every
   abstain by name, collapses restatements by key).
3. A full extractor framework in the library, with the consumer's checks as plug-ins.

## Decision outcome

Option 2. Option 3 would move the consumer's domain checks into the library for no gain: the
consumer composes `quote_abstain` with its own checks in one function, and `keep_grounded` counts
whatever names that function returns. The abstain names `quote_abstain` returns are fixed
(`QUOTE_ABSTAINS`); a consumer whose names predate the library maps them in its own code.

### Consequences

- Good: one definition of "verbatim" and of "the value is in the quote".
- Good: `kept + sum(abstain) == len(items)`: nothing is dropped without a name.
- Neutral: a check function returns its grounded form or a `str` abstain name, so the grounded
  form must not itself be a `str`.
