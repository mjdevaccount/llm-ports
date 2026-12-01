---
status: accepted
date: 2026-12-01
---

# A setting the wire never sees is said out loud; the connect bound survives a per-call timeout

## Context and problem statement

Two adapter facts disagreed with what a caller was told.

First, `GenRequest.settings` is documented as sent to the model as given, but the pydantic-ai
adapter sends only the top-level keys the vendor layer declares (`ModelSettings`), plus
`extra_body` and provider-prefixed keys. A local server's sampler knobs (`min_p`,
`repeat_penalty`, `typical_p`) and the common spelling `stop` were dropped before the wire with
no warning. Only keys a model class declares unsupported produced a `CallWarning`.

Second, the shared client carries a 5 s connect bound (`CONNECT_TIMEOUT_S`), but each call set
`timeout` to one float, the attempt's bound, which replaced it. A probe of the wire showed
`connect: 30.0` on a 30 s call: a host that accepts no connection spent the whole attempt,
leaving nothing for a retry or a fallback tier.

## Decision drivers

- A dropped setting changes the experiment; the caller must see that it was dropped.
- No silent forwarding: an unknown key sent to a hosted API can fail every request.
- A connect failure should be cheap, so the deadline is left to retry and fallback.

## Considered options

1. Forward every unknown top-level key into `extra_body`.
2. Warn on every unknown top-level key, naming the known spelling or `extra_body`.
3. Leave both as they were and document them.

## Decision outcome

Option 2, and the connect bound kept.

- `unsupported()` returns a `CallWarning(kind="unsupported")` for a top-level key outside
  `ModelSettings` and not prefixed with a model family the call may reach (`openai_logprobs` is
  known). A family is read from the pydantic-ai model class's module, subclasses and fallback
  members included, never from `model.system`: an OpenAI-compatible model on an Ollama, DeepSeek
  or OpenRouter provider reads the `openai_` settings. The
  detail names the known spelling (`stop` → `stop_sequences`, `max_completion_tokens` →
  `max_tokens`) or `extra_body`, which is sent to the server as given.
- `call_settings` sets `timeout` to `httpx.Timeout(attempt, connect=min(CONNECT_TIMEOUT_S,
  attempt))` for a model that takes an `httpx.Timeout` (the `openai` and `anthropic` families,
  every member of a fallback chain); any other model is sent the attempt's bound in seconds, as
  before, because some (Google's GenerateContent, Mistral) refuse the object and fail the call.
  Its connect bound is its own client's. A request's own `timeout` setting is kept as given.

### Consequences

- Good: a role that sets `min_p` at top level sees why its samples did not change.
- Good: a refused connection fails in 5 s, not in the whole attempt.
- Bad: a caller that set unknown keys on purpose now gets one warning per call per key; moving
  them under `extra_body` (or removing them) silences it.
- Option 1 stays open: forwarding is a per-provider decision a later ADR can make for
  self-hosted tiers only.
