---
status: accepted
date: 2026-12-11
---

# `generate` asks a web call once, and can ask a cut thinking reply again without thinking

Decided in the release after 2.9.0. Builds on ADR-0001 and ADR-0028.

## Context and problem statement

Two rules about when `call.generate` asks a model again were written in a consumer's facade. Both
are about the call, not about the consumer, and a second consumer would have to write them again.

**A web call.** `generate(web=True)` says the tier fetches pages the prompt never rendered. On such
a tier one request is a whole research pass: search, fetch, rerank, answer. When the answer failed
validation, the re-ask sent the validator's message as a new turn, and the tier ran the whole pass
again with that message as its question. Measured on one consumer: a role spent about 220 seconds
to fail twice, several times a day, and the validation text arrived at the reranker as a query,
which rejected it.

**A thinking reply cut by the token ceiling.** A hybrid thinking model can spend its whole ceiling
reasoning and return no content. Measured on one consumer: 15 of 382 calls of a thinking vision
role ran to the ceiling with empty output. The same request with thinking off answers in a
fraction of the tokens. Raising the ceiling only moves the point where it happens.

## Decision drivers

- A re-ask is spent only where it can produce a different answer.
- The rule lives where the call is made, so every consumer and every call path gets it.
- Tokens that were spent stay visible on the trace.
- A role that does not ask for the new behaviour is unchanged.

## Decision

1. **`generate(web=True)` sends `output_retries=0`.** A reply that does not validate is the call's
   outcome (`invalid`). The role is unchanged; only the call's copy is. `grounded` and `verified`
   reach `generate` and inherit it.
2. **`Role.unthink_on_cut`** (default False). When it is set, the role thinks, and a tier's reply
   is `truncated`, `generate` asks that tier once more with thinking off and returns the second
   ask's result, including its failure.
3. **The first ask keeps its own trace.** It is an error generation with the tokens it spent.
   `llm_thinking_cut_reasked` (WARNING) names the role and the reason.
4. **Both asks share the call's one deadline.** The second ask runs before the tier is settled, so
   fallback to another tier is decided on the second result.

## Considered options

- **Leave both in the consumer's facade.** That is where they were found. Each new consumer, and
  each call path that does not go through that facade, would miss them.
- **Turn thinking off on the second ask for every thinking role.** A role whose answer needs the
  reasoning would get a worse answer silently. The role opts in.
- **A caller-set `output_retries` that survives `web=True`.** No measured case where a second
  research pass fixed an invalid reply; the option can be added when one exists.

## Consequences

- A web call whose reply is invalid fails on the first ask instead of the second. It is still an
  error on the trace.
- A consumer that wrapped `generate` to do either of these can delete the wrapper and set
  `unthink_on_cut` on the role.
- `Role` gains one field, added last so positional construction is unchanged.
