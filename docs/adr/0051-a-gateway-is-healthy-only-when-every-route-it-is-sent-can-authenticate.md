---
status: accepted
date: 2026-12-03
---

# A gateway is healthy only when every route it is sent can authenticate

## Context and problem statement

A LiteLLM proxy in front of several vendors answers `GET /health/liveliness` 200 and lists every
configured model name on `GET /v1/models` whether or not that name's key resolved. A consumer that
judged the proxy by those two reads said "ok" while a vendor route had a blank key: every call to
that route failed, and the health field could not fire on the failure it existed for. A name the
proxy does not serve at all is worse: a 400 "Invalid model name" on every call, also invisible to
liveliness. `GET /v1/model/info` cannot answer either, because the proxy strips `api_key` from every
deployment it returns.

The first consumer built both reads by hand, then a per-route probe, a single-flight cache and a
fold rule. Each is generic to any LiteLLM deployment, so the second consumer would copy them.

## Decision drivers

- A health field that can fire on the failures it is for: a missing name, a keyless route, a
  rejected key.
- No tokens spent to look.
- Never a lying red (a probe that broke is `unknown`), never a lying green (zero routes probed is
  not "all passed"; an unmeasured counter answer is not `keyless`).
- A warn nobody can clear is a warn everyone ignores: a dead route the consumer never sends must
  be visible but must not hold the status at `warn` forever.
- A slow vendor must not make a hurried caller cache a truncated answer for a slower watcher.
- The consumer keeps its values: the URL, the key, which names it sends, which routes to probe.

## Considered options

1. Leave the reads in each consumer.
2. A `Probe` port implementation (`ports.Health`).
3. A thin adapter, no new port: `adapters.litellm_proxy.routes` (the per-route probe) and
   `adapters.litellm_proxy.health` (the fold), values injected through `GatewayConfig`,
   `required_models`, `select` and `judge`.

## Decision outcome

Option 3. There is one gateway (a port with one implementation mirrors the SDK and earns nothing),
and `Health`'s up/down/unknown cannot carry "up, but this route is keyless and that name is
missing", which is the point of the read.

The route probe asks `POST /utils/token_counter?call_endpoint=true` per vendor chat route: the
proxy resolves the deployment and calls the vendor's free token-count endpoint with that
deployment's key. The answer says who counted: the vendor (`ok`), the vendor refusing the key
(`auth_failed`), a local fallback tokenizer or the proxy's own "No <vendor> API key is set" 401
(`keyless`), anything else (`unknown`). Gemini's counter forwards only `contents`, so every probe
carries both `messages` and `contents`; a messages-only probe made the proxy raise a 500 traceback
on every probe of a Gemini route. Routes with an `api_base` (a self-hosted server with a placeholder
key) and embedding routes (whose counter answers None) are not probed by default.

The probe is single-flight per event loop and bounded by its own budget. A caller that waits less
gets an uncached `unknown` while the probe finishes into the cache, so the health read on a hot
path cannot blind a watcher that waits the full budget. An all-`ok` roll-up is cached ten minutes;
anything else one minute, so a fixed key clears soon.

The health fold: liveliness non-200 or unreachable is `down`; an unreadable model list or a
required name absent is `warn`; a keyless or rejected route that the consumer sends is `warn`; a
dead route it does not send is named in `reason` with `status` unchanged; a route probe that could
not look leaves `status` alone; a fail-open past the proxy in the last fifteen minutes turns an
otherwise-`ok` status to `warn`; a broken probe is `unknown`. Only `status` is an alerting signal.

### Consequences

- Good: the consumer's binding holds values only; the measured counter shapes live with the
  adapter that reads them, tested in every direction.
- Bad: the counter shapes are LiteLLM-version facts. A new proxy release can answer a shape the
  judge has not seen; it reads `unknown`, never `keyless`, and the consumer may inject its own
  judge until this one learns it.
