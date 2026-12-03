---
status: accepted
date: 2026-12-03
---

# One Langfuse client per process, and a line-item feed that never reads empty

## Context and problem statement

The Langfuse adapters (`tracer`, `prompt_source`, `ledger`, `labels`) take a client or its async
API; building that client was left to each consumer. The first consumer measured three ways a
default-built SDK 5 client goes wrong, all silent:

1. SDK 5 is OpenTelemetry-native. With no `tracer_provider` it attaches its span processor to the
   global provider and exports every `gen_ai.*` span, so a GenAI span the consumer's own tracing
   emits lands in Langfuse as a second priced generation: two generations and twice the cost per
   call, and Langfuse's spans leak into the consumer's trace backend.
2. The SDK's resource manager is a singleton per public key: the first client built fixes the
   provider and filter for every later one with that key, so one constructor with SDK defaults
   anywhere in the process undoes (1) depending on import order.
3. An SDK 5 client against a server older than 4.59 drops every span inside its background
   exporter, with no warning to the caller.

The same consumer also read the per-call feed (one row per generation) from the Observations API
v2 by hand, with the version routing (v3 has no Observations v2), the unpriced-is-not-free rule
and the None-not-`[]` contract each written once in its own module.

## Decision drivers

- Spend counted once: a private provider and Langfuse's own export filter on every client.
- A server that cannot take the spans is refused loudly; a server that cannot be asked is not.
- A mask that raises must not cost the span.
- Unknown is never zero: an unreadable feed is None, an unpriced call's cost is None.
- The request budget is the caller's, never the SDK's default (60 s, two retries).
- The consumer keeps its values: keys, host, its mask, its metadata keys, its row shape.

## Considered options

1. Leave the factory and the feed in each consumer.
2. A new port for the feed.
3. `adapters.langfuse.client`: a `client()` factory (probe, private provider, own-span filter,
   guarded mask) and `ServerVersion` (cached async major with a last-known fallback); and
   `adapters.langfuse.observations.LangfuseObservationFeed` over the SDK's async API, returning
   typed `Observation` rows.

## Decision outcome

Option 3. The factory is not a port (there is one SDK), and the feed has one implementation; a
port would mirror the SDK and earn nothing.

`client()` builds a fresh client per call and leaves caching to the consumer, who must cache it per
public key (driver 2): a library-level cache would hide which keys a process built for. The
provider and filter cannot be overridden through `**options`. `ServerVersion.major()` holds a good
read ten minutes; a failed read answers the last known major for one minute (the version moves only
at a deliberate upgrade, and the probe fails most during that upgrade's restart), and with no good
read ever it is None, never cached.

The feed reads only on a server whose major is 4 or more (None is unreadable, not "new enough"),
sends `timeout_in_seconds` and `max_retries` on every request, sorts newest-first itself, and
filters on `metadata` keys the consumer names, so it carries none of the consumer's field names.

### Consequences

- Good: the consumer's client module and feed module become bindings; the three silent failure
  modes are tested here in both directions.
- Bad: the consumer must hold the per-key cache; a consumer that calls `client()` twice with one key
  gets two clients, and the SDK keeps the first one's provider for both (harmless here: both are
  private and filtered, which is the point of always building through `client()`).
