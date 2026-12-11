---
status: accepted
date: 2026-12-11
---

# A llama.cpp server is asked what it is

Decided in the release after 2.6.0. Builds on ADR-0022 and ADR-0024.

## Context and problem statement

The library spoke to a self-hosted model through the OpenAI wire only, and that wire says nothing
about the server behind it. Three things followed:

- **A context window was a table value.** `ModelInfo.context_window` is what the consumer wrote;
  the window a `llama-server` really has is the `--ctx-size` it was launched with, divided over its
  slots. A table that disagreed with the launch flags made `context="check"` pass a request the
  server then truncated or refused.
- **A self-hosted model had no token count.** The one `TokenCounter` was a gateway's count
  endpoint (ADR-0024). A model reached directly had none, so its roles ran with `context="off"`.
- **The health probe read a loading server as it read any other.** `HttpProbe` asks `/v1/models`,
  which does not say whether the model is loaded.

`llama-server` answers all three on its own endpoints: `/health`, `/props`, and `/apply-template`
with `/tokenize`.

The review that led here also proposed a new failure kind for a loading server. A request sent
while the model loads is answered 503, and 503 already classifies as `overloaded`, which is
retried by the wire policy and whose rule a tier may set (ADR-0021). No new kind is needed.

## Decision drivers

- The adapter rule: an adapter is added for a provider in use.
- Existing ports, no new ones: `Probe` and `TokenCounter`.
- A count is exact or absent (ADR-0024); a probe never calls a live server dead (ADR-0022).

## Decision

`adapters.llamacpp`, on the `http` extra:

1. **`LlamaCppProbe`** is a `Probe` over `/health`. 200 is `up`. The server's own
   "Loading model" 503 is `unknown` with reason `loading`: a breaker opens on `down` only, and a
   loading server is not dead. Every other answer reads as `HttpProbe` reads it.
2. **`read_props`** returns `ServerProps(n_ctx, total_slots, model_path)` from `/props`, or None
   when the server could not be read. A field the reply lacks is None. What to do with a window
   that disagrees with the table is the consumer's decision; the library reports it.
3. **`LlamaCppTokenCounter`** is a `TokenCounter`: the message list goes to `/apply-template`, the
   prompt that comes back goes to `/tokenize`, and the count is the number of tokens, method
   `tokenizer`. A request with tools is `unsupported`, because `/apply-template` renders messages
   only and a count without the tool definitions would be an undercount presented as exact.
4. **No new failure kind.** A loading server's 503 stays `overloaded`.

## Considered options

- **Read `/slots` for a busy signal.** It reports per-slot `is_processing`, but capacity is decided
  once, by the consumer's own ladder (ADR-0045); a second reader would disagree with it under
  load. Not added.
- **Overwrite `ModelInfo.context_window` from `/props` at boot.** The table is the declaration a
  consumer reviews; a value that changes when a server restarts with other flags is not one.
- **Put llama.cpp `timings` on the stamp.** It needs the wire capture to keep a non-standard block
  of every reply, streamed ones included. Left for its own change.

## Consequences

- A consumer with a `llama-server` can give its self-hosted roles `context="check"` and compare
  the table's window with the server's at boot.
- The count is the server's template and tokenizer, so it matches what the server will read to
  within a begin-of-sequence token the server may add itself; the budget's margin covers it.
- Behind a model-swapping proxy the base URL is the proxy's pass-through to one model's server,
  and a request there may make the proxy load that model. Probe a swapped model only when loading
  it is acceptable.
- Not covered: `/slots`, `/metrics`, `timings`, and a server in router (multi-model) mode.
