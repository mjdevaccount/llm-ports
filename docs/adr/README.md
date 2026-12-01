# Architecture decision records

Why the library is shaped the way it is, with the evidence that decided it. Each record follows
[MADR 4](https://adr.github.io/madr/). Docstrings state the contract and point here with
`Rationale: ADR-NNNN.`; what changed release by release is in [`CHANGELOG.md`](https://github.com/mjdevaccount/llm-ports/blob/main/CHANGELOG.md).

The first eight were recorded together in 0.12.0, after the fact: each decision had shipped
earlier, and its reasoning lived in docstrings until then. The release that made each decision is
named in its record.

| ADR | Decision |
|---|---|
| [0001](0001-named-outcomes-never-raise.md) | A model call ends in a named outcome and never raises; `Judge` is the one port that raises |
| [0002](0002-grounded-prose-by-construction.md) | Grounded prose by construction: the model cites a value by id, code prints the value |
| [0003](0003-the-number-law-compares-by-value.md) | One number law, comparing figures by value, digits and spelled-out |
| [0004](0004-digit-free-context.md) | Context a digit-free writer reads is digit-free too |
| [0005](0005-character-whitelist-grammar.md) | The digit-free grammar is a character whitelist, not a negated class |
| [0006](0006-data-rights-in-prov-o-terms.md) | Data rights and lineage in PROV-O terms, with one deterministic print gate |
| [0007](0007-one-observation-lifecycle.md) | One observation lifecycle; unmeasured usage is unmeasured, never zero |
| [0008](0008-prompt-packs-named-by-content-sha.md) | Prompt packs live in the repo and are named by a content sha |
| [0009](0009-httpx2-client-under-the-pydantic-ai-adapter.md) | The pydantic-ai adapter hands its provider an httpx2 client and bridges a legacy httpx transport |
| [0010](0010-a-standalone-learning-loop-core.md) | A standalone learning-loop core (`llm_ports.learn`): one gate, one run ledger port, one labelled-example contract |
| [0011](0011-label-names-follow-the-stores-own-rule.md) | Label score names follow Langfuse's score-config rule (`label-<role>`); reads accept the old `:` spelling |
| [0012](0012-a-judge-earns-trust-from-labels.md) | A judge earns trust from human labels per judge model (`calibration.trust`, `kappa_ci`, `score` metadata) |
| [0013](0013-forecast-scoring-in-a-standalone-core.md) | Forecast scoring in a standalone core (`llm_ports.forecast`); fitters and non-binary scores in four adapters |
| [0014](0014-a-persons-label-relayed-by-code.md) | A person's label can be relayed by code (`put` with `by`), on the same score config, completing its queue item |
| [0015](0015-a-combiner-is-judged-walk-forward.md) | A combiner is replayed walk-forward, shrunk toward a prior, and tuned only on the past (`forecast.walk`, `PriorPool`, `adapters.optuna`) |
| [0016](0016-seams-to-bigger-ml-engines.md) | Seams to bigger ML engines: run ids, artifact URIs, a `ModelRegistry` port, conformance suites, and MLflow as the first engine adapter |
| [0017](0017-prompt-tuning-on-gepa-core.md) | Prompt tuning runs on the `gepa` core behind a caller's evaluator; the study UI is launched on demand |
| [0018](0018-the-work-market-declaration-side.md) | The work market's declaration side is a core subpackage (`llm_ports.market`); packs from other distributions load through pluggy entry points (`adapters.pluggy`) |
| [0019](0019-a-result-names-what-was-measured-what-it-cost-and-who-answered.md) | A result names what was measured (`Usage`, summed over every request), what it cost (`Cost`: gateway, then a `Pricer`, then unknown) and who answered (`Answered`) |
| [0020](0020-a-failure-has-a-kind.md) | A failure has a kind (`Failure.kind`) under coarse outcomes; `refused` is the seventh outcome, a cut reply is `truncated`, a bug is `internal` |
| [0021](0021-one-retry-owner-and-a-total-deadline.md) | One retry owner (the adapter's loop, keyed on `Failure.kind`, a `WirePolicy`) and a total `Deadline` over the whole call; a cancel propagates; a slot is taken inside the deadline |
| [0022](0022-the-model-table.md) | The model table: schema 2 states each model's capabilities and its provider by name; capability is checked before the wire; providers and packs load through one strict plugin contract; a never-read gate fails closed |
| [0023](0023-a-chat-port-beside-generator.md) | A `Chat` port beside `Generator`: messages in, events and new messages out; tools run by the adapter under a timeout and an output budget; `max_steps` bounds the loop; ADR-0001 holds for streams |
| [0024](0024-context-is-measured-not-estimated.md) | Context is measured, not estimated: an exact `TokenCounter` or None; `Role.context` checks or trims before the wire; unknown sends; turns are trimmed whole; the cache hint follows the stated capability |
| [0025](0025-otel-is-a-tracer-names-are-pinned.md) | OpenTelemetry is a `Tracer` (`OtelTracer`, composed with `TeeTracer`); every GenAI name is pinned in `observability.semconv` and a weekly job diffs it against HEAD; bodies stay off OTel; `gen_ai.system` is gone; one end payload on every exit, cancel included |
| [0026](0026-a-pack-has-an-identity-beside-its-content-sha.md) | A pack has an `identity` (`byte_sha` over the manifest and the closed template set) beside its frozen `content_sha`; CRLF is refused; the manifest is resolved by the library |
| [0027](0027-a-reply-may-round-one-input-value.md) | The per-call number grader licenses ONE input value shown coarser (`numbers.rerenders`: rounded to the decimals written, a scale, a percentage); a bare whole number is never a rounding; belts over printed values stay exact |
| [0028](0028-a-role-may-make-a-grader-an-acceptance-gate.md) | `Role.gates` names the graders that are acceptance gates: a failing reply is re-asked through the validator seam, then returned `invalid` with no value; its scores are still stamped and handed to `on_scores` |
| [0029](0029-a-judge-is-measured-claim-by-claim.md) | A judge is measured claim by claim: four labels (`supported`, `derived`, `not_in_input`, `contradicted`) with a materiality flag; agreement per label one-against-the-rest with its interval; a stable hash split; paraphrase flips; the consumer's inference rules reach the rubric as law 5 |
| [0030](0030-a-derived-figure-is-rechecked-in-code.md) | A `derived` figure is re-checked in code (`grounding.derive`: a closed `ast` grammar, the chain held to its result and the facts, a tolerance with an abstain band); `evals.settle` rules only where code is authoritative: a breaking figure is `contradicted`, a holding one confirms a grounded label and never overturns an ungrounded one; number-law refusals are hints |
| [0031](0031-a-judge-is-asked-one-claim-at-a-time.md) | A judge is asked one claim at a time: code decomposes the reply (`evals.decompose`: one claim per JSON scalar or prose sentence), numbers the Input as facts, settles only `supported` (a verbatim value, a licensed figure); the judge gets one claim per call under a grammar fitted to the question (contradiction-only for a closed-set value or a stated absence), and a verdict whose quote is not in the facts abstains |
| [0032](0032-the-research-scratchpad-stays-first.md) | The research scratchpad stays first: on a measured image extraction its position made no difference (p = 0.43; the errors were perceptual), and it is kept first for auditability |
| [0033](0033-one-tool-list-every-agent-runtime.md) | One `Tool` list serves every agent runtime: `call.tools.run_tool` is the one dispatch (timeout, middle cut, never-raise error, call hook), `adapters.mcp` and `adapters.claude_agent_sdk` project onto `MCPServer` and `SdkMcpTool`; the declared schema is advertised verbatim; the boundary marker is opt-in off the `Chat` path |
| [0034](0034-a-chat-over-the-agent-sdk-loop.md) | `adapters.claude_agent_sdk.AgentSdkChat` is the `Chat` port over `claude_agent_sdk.query`: the request's tools only (built-ins off, `dontAsk`, a deny hook), the SDK keeps the session (`resume` in `settings`, the id in `stamp`), every ending a named outcome (a run with no result is `malformed_response`, a CLI exit `server` / `exit_code=N`), untrusted output marked |
| [0035](0035-a-grounded-verdict-cites-its-evidence.md) | A grounded verdict cites its evidence or abstains: on a `grounding` question, `read_verdict` returns `abstained` for a `supported` or `derived` with neither a quote nor a fact id; a `contradiction` question's `consistent` needs none |
| [0036](0036-a-consumer-callback-never-breaks-the-call.md) | A consumer callback never breaks the call: every `on_event` goes through `observability.guarded_events`, any other callback that raises is reported as `llm_hook_failed`; `on_ok`, `on_scores` and `score` are telemetry (the result is returned), `admit` is policy (a raise refuses as `gated`); a tracer that fails to open gets a `NoopGeneration`, and the OTel span ends in a `finally` |
| [0037](0037-a-setting-the-wire-never-sees-is-said-out-loud.md) | A setting the wire never sees is said out loud: a top-level key outside `ModelSettings` (and not provider-prefixed) is a `CallWarning(kind="unsupported")` naming its known spelling or `extra_body`; the per-call `timeout` keeps the client's connect bound (`httpx.Timeout(attempt, connect=min(5, attempt))`) |
| [0038](0038-the-number-grader-reads-the-whole-input-in-whole-words.md) | The number grader reads the whole input, in whole words: `generate` and the conversation path grade and gate against `system + "\n" + prompt`; `numbers.loose` licenses a spelled number only by the same whole number word in an input (or a whole word it is the tail of), never by a substring ("ten" in "content") |
| [0039](0039-facts-are-the-producer-half-of-slots.md) | Facts are the producer half of slots: `grounding.facts.Fact` validates its id against `slots.ID`, and `FactBook` records facts and a `stale:<source>` marker per dark source with windows the caller passes; formatting stays with the caller |
| [0040](0040-a-working-citer-and-a-fail-soft-verify.md) | A working Citer and a fail-soft verify: `rag.cite.citation_schema` types only the call's chunk ids, with the text cap inside the pattern; `GenerateCiter` re-asks once on audit problems and reports the rest in `extras`; `verify` ends `unavailable` on `GrounderUnavailable` (now in `ports`) without guessing a verdict |
| [0041](0041-claims-code-lists-what-holds.md) | Claims over facts: `grounding.claims` evaluates `{subject, relation, object}` over the fact table and a baseline; `true_claims` offers only the comparisons `check` passes, so an output grammar built from them cannot state a false one |
