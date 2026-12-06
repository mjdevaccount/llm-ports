---
status: accepted
date: 2026-12-06
---

# An entailment checker judges claims behind the claim-judge port

Extends ADR-0031 (`evals.claim_judge`) with a second kind of `ClaimJudge`; changes nothing in it.

## Context and problem statement

`claim_judge.grade` decomposes a reply in code, settles what code can, and asks a `ClaimJudge`
about each claim that remains. The one `ClaimJudge` shipped, `GenerateClaimJudge`, asks a language
model. When that model is the same model, or the same family, as the one that wrote the reply, its
errors correlate with the writer's.

The library already holds a checker of a different family behind its own port: `Grounder`
(`ports`), implemented by an encoder that flags unsupported token spans
(`adapters.lettucedetect`), a rule set, or an HTTP client of either. It answers one question per
claim: do these spans support this text? There was no way to put it behind the claim pipeline, so
a consumer could not grade a checker and a model on the same claims under the same case rule.

## Decision drivers

- One decomposition, one pre-match and one case rule (ADR-0029) for every judge, so two judges'
  numbers differ only by the judge.
- A checker must never be read as answering a question it cannot ask: it has no notion of
  `derived` or `contradicted`.
- Never raise across a port; an unreachable checker is a counted outcome, never a guessed verdict.
- No new label, outcome or schema field.

## Considered options

1. A second `grade` for checkers.
2. An adapter, `GrounderClaimJudge`, that is a `ClaimJudge` over any `Grounder`.
3. Make `Grounder` async and four-labelled.

## Decision outcome

Option 2, in `evals.grounder_claims`.

- A `grounding` question gets `supported` (the spans entail the claim) or `not_in_input`.
- A `contradiction` question abstains: "not entailed" is not "contradicted", and failing a case on
  it would answer a question the checker never asked.
- A claim with no facts abstains.
- Any exception from the checker, `GrounderUnavailable` included, is the claim's `could_not_run`.
- Every fact is passed as a span, so the checker reads the same premise a model judge reads.
- The synchronous port is called in a worker thread, so a blocking client does not stall the loop.
- `text_of` lets a consumer render a structured field (`path: value`) rather than the bare value.

Option 1 duplicates the pipeline and lets two judges drift apart. Option 3 breaks every existing
`Grounder` for a capability a checker does not have.

### Consequences

- Good: a model judge and a checker are graded on identical claims and compared by one number.
- Good: a consumer can combine the two (abstain when they disagree) from the claim verdicts alone.
- Bad: on a field asked only for a contradiction, a checker contributes nothing; its coverage there
  is zero, and `CaseRuling.counts()` shows it as abstentions.
- Neutral: a checker's `score` stays on its own scale; it is reported in the reason, never compared.
