---
status: accepted
date: 2026-12-11
---

# A gateway the table names is read, or the table is refused

`[providers.<name>].gateway` selects the gateway reader and classifiers of the provider the table
builds. A value nothing can read is `TableInvalid`.

## Context and problem statement

A provider section takes a `gateway` key: "which gateway's response headers the provider reads,
when one stands in front" (`call.models.ProviderSpec`). The table parsed it and
`OpenAICompatibleFactory.build` never read it. A generator built by hand could be given
`gateway=litellm_proxy` and `extra=(litellm_proxy.classify_gateway,)` (ADR-0019, ADR-0020); a
generator built from the table could not.

So for a table-built provider behind a LiteLLM proxy:

- the cost the proxy reported, and the deployment that served an alias, were not read;
- a 429 for a spent budget was `rate_limited` and retried, where the classifier names it `quota`,
  which no rule retries (ADR-0021).

The key was accepted and did nothing: a table that said `gateway = "litellm"` read the same as one
that did not.

## Decision drivers

- A key the table accepts changes what is built, or is refused.
- The table names a gateway by a word, not by an import path: a table is data.
- A consumer with its own gateway reader keeps the constructor arguments.

## Considered options

1. Remove the key.
2. A map inside the factory from the value to the LiteLLM reader.
3. The factory is given its gateways; the table selects one by value.

## Decision outcome

Option 3. `OpenAICompatibleFactory(gateways={"litellm": (litellm_proxy,
(litellm_proxy.classify_gateway,))})` names what a section's `gateway` key may select: a reader and
its classifiers. `build` passes the reader as `gateway=` to the generator, the chat and the
embedder it builds, and the classifiers as `extra=` to the generator and the chat. A section whose
value the factory was given no reader for raises `TableInvalid` at `providers.<name>.gateway`,
naming the known values. A section with no `gateway` key builds what it built before.

Option 1 leaves the table unable to say what a hand-built generator can. Option 2 makes one
adapter import another, which the `adapter-independence` contract forbids: the composition root
is where two adapters meet.

### Consequences

- Good: a table-built provider behind a LiteLLM proxy reports the proxy's cost and deployment, and
  stops retrying a spent budget.
- Bad: a table that carries a `gateway` key loaded before and is refused now, until its factory is
  given that gateway. That table was being read as if the key were absent.
- Neutral: the embedder takes no classifiers, so a spent budget on an embedding call is still
  `rate_limited`.
- Not covered: the proxy's own retry and fallback counts (`attempts_from_headers`) are still read
  by no one. `GatewayReader` has no method for them.

## More information

`tests/adapters/pydantic_ai/test_factory.py` pins each direction: with the key the cost source is
`gateway` and a budget 429 is `quota` after one request; without it the cost header is not read and
the same 429 is `rate_limited` and retried; an unknown value is refused by path.
