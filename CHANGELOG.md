# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Why a design is the way it is lives in
[`docs/adr/`](https://github.com/mjdevaccount/llm-ports/tree/main/docs/adr).

## [Unreleased]

## [2.23.0] - 2026-12-12

### Added

- `call.roster`: `ToolSpec` declares a plain coroutine function as a tool, and `Roster` serves a list
  of them as `Tool`s on any runtime, encodes each answer as JSON and reports every call once as a
  `RosterCall`: one that raised, was cancelled or named no tool included. (ADR-0089)
- `call.conversation.converse`: one turn of a continued conversation over a backend that keeps its
  sessions or one that does not. It resends or resumes, runs a lost session once more with the
  earlier turns when nothing was shown yet, appends the finished exchange to a `SessionHistory`, and
  always ends in exactly one `TurnDone` or `TurnFailed`. (ADR-0090)
- `call.assistants.Assistants`: the assistants a process offers, by id, with a declared default and
  a bounded health read that one broken assistant cannot fail. (ADR-0090)
- `adapters.claude_agent_sdk.session_lost`: recognises a call that failed because the CLI no longer
  has the session it was told to resume. (ADR-0090)

## [2.22.0] - 2026-12-12

### Added

- `call.resilience.group_slots`: per-model facts as limiter groups and their counts, the rule
  `LocalLimiter.for_models` already used, in the shape `SharedLimiter(slots=)` takes. (ADR-0088)
- `conformance.check_slot_store(lapse_s=)`: the short lease its lapse check claims with, for a store
  that cannot keep 0.05 s.

### Changed

- `PydanticAIChat(limiter=)` holds a slot per model request instead of one for the whole call: taken
  before the request, kept across its re-sends and until its stream closes, given back before the
  tools run. `stamp["limiter_wait_s"]` is the sum of the waits. A wait past the limiter's bound on a
  later step still ends the call `rate_limited` / `local_limiter`, now with the steps it produced.
  Until now one slow tool held its group's slot, and a tool calling its own group at one slot
  waited for its caller until the deadline. (ADR-0088)

## [2.21.0] - 2026-12-12

### Added

- `PydanticEvalsJudge(limiter=)`: the judge takes a slot like the generator, the embedder and the
  reranker, in its role's model group and under its role's priority. The wait is inside
  `deadline_s`; one that does not end raises `SlotWaitExceeded`, which the shared failure table now
  reads as `rate_limited` / `local_limiter`. Until now a judge was the one call a shared slot count
  did not see, so a server at its cap refused it while the counted calls took turns. (ADR-0088)

## [2.20.0] - 2026-12-12

### Changed

- `call.batch.run` raises what `call` raised, as itself, with the task group that carried it as
  `__cause__`. It used to raise the `ExceptionGroup`, so a caller's `except SomeError` around a
  loop it had moved onto `run` stopped matching. (ADR-0087)

- `evals.golden.fire` (and `fire_pack`) run through `call.batch.run`: the first item the model
  never answered (`gated`, `unavailable`) stops the run. A model server that was down used to cost
  one full call, retries included, for every golden item. An item the run never sent still has a
  result: `outcome` is `not_run`, `verdict` is `error`, and `reason` starts with `golden.NOT_SENT`.
  `fire_pack`'s `could_not_run` reason ends with `; N not sent` when there were any.

### Fixed

- `call.batch.run`: a call that ended cancelled, with nothing cancelling the run, left its item
  and every later one deferred with `stopped` None. The run now stops with
  `stopped == batch.NO_RESULT`. Cancelling the run itself still cancels it.

## [2.19.0] - 2026-12-11

### Added

- `call.batch`: `run` runs one call over many items, a few at once, and returns a `Batch` of
  `done`, `failed` and `deferred`. The first outage (`not_the_input`) stops the run and defers the
  unsent items; an optional `FailureBudget` does the same for a run of real failures. Tokens are a
  strict sum. (ADR-0087)
- `Priority` (`interactive`, `standard`, `background`): `GenRequest.priority` and
  `ChatRequest.priority`, named by a tier (`[tiers.<name>] priority`) or a role
  (`Role(priority=)`). `LocalLimiter` serves a better class first. (ADR-0088)
- `call.resilience.SharedLimiter` and the `SlotStore` port: one slot count per group across
  every process on the store, held under a lease. `testing.MemorySlotStore` is the reference
  store and `conformance.check_slot_store` its contract. A store that raises or does not answer
  within `store_timeout_s` never holds a call: it runs without a shared slot and
  `slot_store_failed` says so. (ADR-0088)
- `PydanticAIEmbedder` and `HttpReranker` take `limiter=`, `group=` and `priority=`: one slot per
  embedding batch and per rerank call, so both are inside the same count as generation. A wait
  past the limiter's bound is `rate_limited` / `local_limiter`. (ADR-0088)

### Changed

- `Limiter.slot` takes a second parameter, `priority`. A `Limiter` written against the old
  signature must add it; adapters now pass it on every call, and `conformance.check_limiter`
  takes a slot under every class. (ADR-0088)

## [2.18.0] - 2026-12-11

### Added

- `evals.calibration.pool` and `Pool`: pairs from several named references pooled, with each
  reference's count kept so a pooled kappa can say what it was measured against. (ADR-0085)
- `evals.calibration.state`: a verdict read as `trusted`, `pending`, `rejected` or `unknown`. A
  judge decided by a replay with no current measurement is `unknown`. (ADR-0085)
- `evals.labels.read_by_labeller` and `read_by_grader`: the stored pair maps read back, malformed
  values dropped, and only the graders the reader declares. (ADR-0085)
- `evals.golden.unanswered` and `UNANSWERED`: the fired results the model never answered (the gate
  refused, or the server gave no reply). (ADR-0086)

### Changed

- `evals.golden.fire_pack` returns `could_not_run` when the model never answered an item. It
  returned `ran` with every such row failed, which a caller read as a failing prompt. `outs` is
  kept on the run; `board` is None. (ADR-0086)

## [2.17.0] - 2026-12-11

### Added

- `observability.llm_session` and `llm_prompt`: context blocks that name the batch run and the
  managed prompt a generation belongs to, read back with `current_session` and `current_prompt`
  by the code that opens an observation. (ADR-0083)
- `observability.caller_hint`: the nearest caller outside the library and the consumer's skip
  paths, for a call that reached the tracer with no category. Never raises. (ADR-0083)
- `call.graders.declared_nulls`: the paths where a None is an answer, listed by the prompt pack
  and typed nullable by the output model. (ADR-0084)

## [2.16.0] - 2026-12-11

### Added

- `evals.labels.top_up` and `room`: bring one topic's review queue back up to a backlog of pending
  replies, never past it. Candidates are read only when the queue has room, and a failed queue
  read, candidate read or write is a `TopUp.reason`.
- `evals.labels.by_labeller` and `by_grader`: one judge model's `(judge, reference)` pairs pooled
  over every topic, against the human and against each declared stronger grader on the replies no
  human labelled.
- `evals.labels.lost`: the labels a surface reported given that the store no longer holds. (ADR-0082)

## [2.15.0] - 2026-12-11

### Added

- `evals.rubric`: a judge and a human answer the same rubric. `measure` returns each item's
  agreement on the rows both sides decided, one pooled agreement, each side's abstentions and the
  share of rows where they agreed an item could be decided. An undecided answer makes no pair;
  `Rubric.unpooled` items keep their own reading and stay out of the pool. (ADR-0081)

## [2.14.0] - 2026-12-11

### Added

- `grounding.restyle`: a model's rephrasing of a line that code rendered, accepted only when it adds
  nothing. `problem` returns the first `Reject` (empty, too long, too many sentences, a number or
  upper-case name the template lacks, a claim the consumer's `Rules.dropped` reports lost) or None.
  `shape_limit` grows with the template and `token_ceiling` is the output-token limit that admits
  every reply the length limit does. (ADR-0079)
- `market.LastKnown.ensure`, `kick` and `latest`, and `GateCache.ensure` and `kick`: wait for the
  first read instead of judging from nothing, start a read from sync code, or serve the last known
  value at once and refresh behind it (with a bounded wait before the first read). (ADR-0080)

### Changed

- `market.LastKnown.get` (and `GateCache.refresh`): callers that find the value stale together
  share one read. The read runs as its own task, so a caller that is cancelled or times out no
  longer cancels it. (ADR-0080)

## [2.13.0] - 2026-12-11

### Added

- `evals.regold`: a labelled gold replayed through judges with the store, the clock and the judges
  injected. `Instrument` is one judge graded by the gold; `Store` is the four-method protocol a
  consumer implements; `Replay` provides `due`, `run_one`, `score_if_complete`, `measure` and
  `board`. A failed case is retried up to `max_attempts` and then reported as a hole, an
  abstention settles a case and stays out of the agreement, and a window scored twice in the same
  state writes one run. `metrics` scores each gold family on its own; `window_start` is the weekly
  window. (ADR-0076)
- `observability.usage_ledger.cost_per_outcome` and `outcome_totals`: what one kept result cost,
  from a consumer's runs per call name (`Outcome`) joined to the ledger's usage. A name the ledger
  never saw costs None and not $0, a name with nothing accepted has no rate, unpriced calls mark
  the sum understated, and compute seconds sit beside dollars. Totals add only measured values
  and count what they left out. (ADR-0077)
- `evals.claim_judge.policy_from_fields`, `check_fields` and `field_spec`: a claim `Policy` read
  from a field map (`kind`, `material`, `ask`, `guide` per field, `sentence` for prose, `*` for
  any field not named). `check_fields` refuses an unknown key, kind or question where the map is
  loaded. A consumer's own pre-match receives the leaf's spec. (ADR-0078)

## [2.12.0] - 2026-12-11

### Added

- `OtelTracer(span_attributes=...)`: a consumer's own span attributes, from the generation's name
  and opening metadata (ADR-0075). Reserved keys are dropped; a hook that raises adds nothing.

## [2.11.0] - 2026-12-11

### Added

- `prompts.output_type(pack, import_roots=...)`: the type a pack's `output_schema` names, by
  `resolve`'s rule (ADR-0026), for a caller that holds no grader registry. None for a pack that
  names none.
- `Floors.standing(agreement)`: `clears`, `open` or `ruled_out` (ADR-0074). `ruled_out` is enough
  pairs with a 95% interval that ends under `min_kappa`: more grades are not expected to earn
  trust. `open` is every other agreement that does not clear.
- `trust(..., reference=...)`: the noun `why` uses for the second label of each pair (ADR-0074).
  The default, `human`, keeps every existing line.

## [2.10.0] - 2026-12-11

### Changed

- `call.generate(web=True)` sends `output_retries=0` (ADR-0072). A re-ask made a web tier run its
  whole fetch again with the validator's message as the question. A reply that does not validate
  is now `invalid` on the first ask.

### Added

- `Role.unthink_on_cut`: a thinking reply the token ceiling cut is asked once more on the same
  tier with thinking off (ADR-0072). Off by default. Emits `llm_thinking_cut_reasked`.
- `LangfuseUsageLedger(read_budget_s=...)`: one bound for a whole read across every request it
  makes, halvings included (ADR-0073). Past it the read is unreadable. None, the default, sets
  no bound.

## [2.9.0] - 2026-12-11

### Fixed

- `LangfuseUsageLedger` reads a long window instead of refusing it (ADR-0071). A time-bucketed page
  that reached the 1000-row limit is read again as two halves cut on a bucket boundary, up to six
  levels deep, so `by_name` over a week answers where it returned None with `usage_read_truncated`.
  A page still full after that, and any full page with no time bucket, is refused as before.

### Added

- `LangfuseUsageLedger.fetch_buckets` and `adapters.langfuse.ledger.MAX_SPLITS`.

## [2.8.0] - 2026-12-11

### Changed

- A tool loop that stops at `max_steps` ends its trace at level WARNING, not ERROR, and emits no
  `llm_call_failed` (ADR-0070). The step cap is the caller's own bound and the tool work is
  returned, so it is no longer counted with failed calls. The result is unchanged (`truncated`,
  `provider_code="max_steps"`) and `llm_max_steps` is still emitted. A reply the token ceiling cut
  stays an error.

### Added

- `PortObservation.warn(status)`: the clean exit then ends the generation at level WARNING with
  that line. `"WARNING"` joins the levels `Generation.end` documents; the Langfuse tracer sends it
  and the OpenTelemetry tracer sets no error status for it.

## [2.7.0] - 2026-12-11

### Added

- `adapters.llamacpp` (the `http` extra): what a llama.cpp server says about itself, behind the
  existing ports. `LlamaCppProbe` is a `Probe` over `/health` that reads the server's own "Loading
  model" 503 as `unknown` / `loading`, never `down`. `read_props` returns the context size and slot
  count the server was launched with, to compare with a table's `context_window`.
  `LlamaCppTokenCounter` is a `TokenCounter` over the server's own chat template and tokenizer, so
  a self-hosted role can run `context="check"`; a request with tools is `unsupported`. ADR-0069.
- A tier bounds one wire request and a streamed reply's first event. `[tiers.<name>]` takes
  `attempt_timeout` and `first_event_timeout`, each a ladder rung; `Role.attempt_timeout_s` and
  `Role.first_event_timeout_s` override them in seconds. `call.generate` and `call.stream` pass
  them down on the call's deadline, which until now carried the total only, so a request that hung
  spent the whole budget and a fallback tier listed for `timeout` was never asked. A role with a
  first-event bound is streamed internally. A table that names neither keeps its fingerprint.
  ADR-0068.
- `Phase` gains `"attempt"`: a request cut by its own bound is `timeout` / `attempt`. It was
  reported as `total`, the same as the call's deadline.

### Fixed

- `call.stream` ends a `Chat` that runs past the call's deadline, `DEADLINE_GRACE_S` after it, with
  a `timeout` / `total` result, as `call.generate` does a generator. Both shipped chat adapters end
  their own call at the deadline; a `Chat` that did not was never cut off.
- A chat adapter's stream ends when its task does. The pydantic-ai and Agent SDK chat adapters
  waited on their event queue alone, so a task that ended without `Finished` left the consumer
  waiting forever; the stream now ends with one `internal` failure. ADR-0068.
- A streamed reply through a legacy httpx transport reaches the caller as it arrives. The bridge
  that carries a legacy transport under the adapter's httpx2 client read every reply whole, so a
  caller of `Chat.stream` who mounted `RecordingTransport`, `FailoverTransport` or any transport of
  their own written against httpx saw all the deltas at once at the end, and closing the response
  could not close the connection. A 2xx `text/event-stream` reply now crosses chunk by chunk; any
  other reply is read whole as before. ADR-0067.

## [2.6.0] - 2026-12-11

### Fixed

- A provider table's `gateway` key is read. `OpenAICompatibleFactory(gateways={"litellm":
  (litellm_proxy, (litellm_proxy.classify_gateway,))})` names the readers a section may select; a
  section with `gateway = "litellm"` then gives the generator, chat and embedder the factory builds
  the proxy's cost and deployment, and the generator and chat its classifier (a 429 for a spent
  budget is `quota`, not a retried `rate_limited`). The key was parsed and ignored. A value the
  factory was given no reader for is now `TableInvalid`. ADR-0066.
- `adapters.claude_agent_sdk` chat: a successful result whose `stop_reason` is `max_tokens` is
  `truncated`, and one whose `stop_reason` is `refusal` is `refused`. Both were `ok` with the cut or
  declined text as the value. The messages made so far are still on the result (ADR-0034).
- `HttpReranker` no longer raises across the port: a status under 400 that is not 200 (a 204, an
  unfollowed redirect) is `malformed_response`, and an invalid URL is a named failure. Both were an
  `AssertionError` or an uncaught `httpx.InvalidURL`.
- A `timeout` that ended a call because the next backoff would pass the deadline keeps the last
  failure's `retry_after_s`, as it already kept its `status`. A 429 with `Retry-After: 60` under a
  30 s deadline is still `timeout` / `total` (ADR-0021) and now carries the 60.

### Security

- A trace sink no longer receives an exception's raw message. `PortObservation.fail` and `.cancel`
  send `failure_reason(exc)`: the class, the first line of the message cut before a `body:` payload,
  and for `fail` the cause. The line is at most `REASON_MAX` (200) characters, where it was 500 of
  the full message. The `internal` failure of the two chat adapters and of the token-count
  preflight carries the same line. ADR-0065.
- `failure_reason` cuts a URL's userinfo and query string (`https://host/path?...`), where a key
  or a DSN password can ride. ADR-0065.

## [2.5.0] - 2026-12-10

### Changed

- `numbers.loose(rerender=True)` reads a clock time as one figure. A reply's clock is licensed by an
  input's clock of the same time, as printed or cut to the second or the minute, and with or
  without the hour's leading zero: "15:10:23" and "15:10" for an input's `15:10:23.717755`, "9:30"
  for its `09:30`. A clock no input shows is read run by run as before, so nothing licensed is now
  refused, and a seconds field on its own ("23 contracts") is still named. ADR-0063.

### Fixed

- `evals.claim_judge.grade` no longer passes a case whose material claims ran past the claim cap.
  A material claim past `CLAIM_CAP` is `could_not_run` (it was `skipped`), so the case is
  `unjudgeable` unless another claim fails it; an immaterial claim past the cap is still
  `skipped`. ADR-0064.

## [2.4.0] - 2026-12-10

### Changed

- `numbers.loose(rerender=True)` licenses a digit run glued to one scale letter when an input writes
  that run with the same letter in parentheses: "401k" or "401K" for an input's "401(k)" is a name,
  not 401 thousand. Another letter, another run or a scale word is still named. An opening
  parenthesis now ends a bare figure, so "5(k)" neither licenses nor is licensed by "five".
  ADR-0062.

## [2.3.0] - 2026-12-06

### Added

- `llm_ports.evals.grounder_claims.GrounderClaimJudge`: any `Grounder` as a `ClaimJudge`, so an
  entailment checker rules the claims `claim_judge.grade` could not settle, under the same
  decomposition, pre-match and case rule as a model judge. A grounding question is answered
  `supported` or `not_in_input`; a contradiction question and an empty fact table abstain; a
  checker error is the claim's `could_not_run`. ADR-0061.
- `llm_ports.cascade`, the pre-call lifecycle: deterministic input checks, coded handlers with a
  declared confidence (`Coded`, `Handlers`, `TableRule`, `StoredAnswers`, `load_rule`), model rungs
  held to reply checks and a calibrated bar (`Rung`, `Lifecycle`, `resolve`), and abstain when
  nothing clears its bar. `Cascade` counts every resolution (`Tally`), emits it, and lands
  decisions, answers, shadow answers and outcomes in the `learn` ledger and example stores.
  `promote` distils rules from outcomes (`distill`), runs a candidate in shadow (`load_rules`) and
  promotes it on a declared held-out exact lower bound (`Bar`); `bounds` holds the Clopper-Pearson
  bounds and the fixed-sequence `calibrate`; `telemetry.health` reads a collapsing no-model rate or
  a spiking abstain rate as `fail`, over a `window` of one process's snapshots (`epoch`) or a
  `fold` of the decision rows. ADR-0060.

## [2.2.0] - 2026-12-05

### Added

- A source usage axis beside the grounding modes (`call.roles`): `Usage` (`cite`, `cite_optional`,
  `restate`), `SOURCE_USAGES`, `CITING_MODES`, `usage_of`, `usage_problems`, `by_usage`,
  `prints_citations`, and `usage_check` (with `NO_LIMIT_REASON`), which refuses every answer when a
  `restate` source declares no usable limit. One policy per source, checked against what each role reads and its
  grounding mode. ADR-0059.
- `grounding.quotes.overlap`, `Overlap`, `OverlapLimit`, `words`, `restate_problems` and
  `restate_check`: an exact word n-gram share and longest shared word run between a restatement
  and its source spans, and a `call.verified` check that re-asks and then rejects a copy.
- `rag.cite.render`: kept claims with numbered citation markers and a source list, or without.

## [2.1.0] - 2026-12-05

### Changed

- `grounding.numbers.loose(rerender=True)` (and so `call.graders.numbers_from_inputs` and the `evals`
  claim checks) licenses a bare whole number from two to twenty written the other way: "two" for an
  input's bare `2`, `12` for its bare "twelve". A sign, unit, percent, scale, decimal or hyphen on
  either side blocks it, and the belts (`rerender=False`) still compare figures as written. ADR-0058.

### Added

- `grounding.numbers.SMALL_WORDS`: the number words read either way, two to twenty.

## [2.0.0] - 2026-12-03

A major: the removals 1.63.0 and 1.64.0 announced. Every other public name is unchanged.

### Removed

- `adapters.sklearn`, `adapters.venn_abers`, `adapters.river`, `adapters.optuna` and
  `adapters.mlflow` (deprecated in 1.64.0). They live in groundwork's `learn-kit`
  (`learn_kit.adapters.*`), and so do their extras: `sklearn`, `venn-abers`, `river`, `optuna`,
  `optuna-dashboard`, `forecast` and `mlflow` are gone from this package.
- `adapters.pluggy` and the `market` extra (pluggy). Reading an installed entry-point group
  (deprecated in 1.63.0, ADR-0056) is gone with it: plugins are built-ins only (ADR-0057). With it
  go `pin=` (and `PACKS_PIN_ENV`, `PROVIDERS_PIN_ENV`), `entry_points=`, `group=`, the `import` and
  `pin` stages, `PackLoad.dist`, the `dist` field of the `market_pack_*` events, `PROJECT`,
  `PROVIDERS_PROJECT`, `PackSpec`, `ProviderHooks` and `provider_hookimpl`.

### Changed

- The plugin loaders are core, with no dependency. `llm_ports.call.plugins` holds
  `load_providers(*, builtins, on_event)`, `builtin`, `hookimpl`, `PluginLoadError`, `PluginStage`
  and `BUILTIN`; `llm_ports.market` holds `load_packs(registry, *, builtins, block, on_event,
  strict)`, `PackLoad`, `PackLoadError`, `PackOutcome`, `PackStage`, `failed`, `packs_loaded` and
  re-exports `hookimpl`, `PluginLoadError` and `PluginStage`.
- Plugins load in the order of `builtins` (no longer sorted). Two built-ins with one name, or one
  plugin object handed in under two names, raise `duplicate`, found before any plugin loads (a
  strict load leaves the registry untouched). Two packs whose `market_actions()` return the same
  `ActionRegistry` are a `duplicate` too, found when the second is built, in load order. A `None` placeholder is no repeated object: each fails as `pending`. A hook is checked with `inspect`: no callable hook,
  or a lookup that raises, is `pending`; a coroutine or generator function (an async `__call__`
  or a `functools.partial` of one included, refused before it is called), or a signature whose parameters are not exactly the loader's arguments (no extra
  defaulted parameter, no `*args` or `**kwargs`, nothing positional-only), is `register`; a
  provider hook that returns anything but None is `register`. `hookimpl` is an identity marker,
  the loader finds the hook by its name: `@hookimpl` and `@hookimpl()` both work, `tryfirst`,
  `trylast` and `optionalhook` are accepted and ignored, and `specname`, `hookwrapper` and
  `wrapper` set to anything but pluggy's defaults (None, False) raise `TypeError` when the plugin
  is imported. `PluginStage` is `register`, `hook`,
  `duplicate` or `pending`; `PackStage` is `validate`, `pack` or `join`; `PackLoad.origin` is
  always `builtin`.
- `ENTRY_POINT_GROUP` is `GROUP` in `llm_ports.market` and `llm_ports.call.providers` (same values,
  `llm_ports.market` and `llm_ports.providers`): it names a loader in errors and events.
- `llm_ports.learn` and `llm_ports.forecast` stay, frozen: the core (`evals`,
  `adapters.langfuse.labels`, `adapters.gepa`) speaks their types and their groundwork homes are not
  on PyPI. `adapters.scoringrules` stays.

### Migration

| 1.x | 2.0 |
|---|---|
| `from llm_ports.adapters.sklearn import IsotonicCalibrator` | `from learn_kit.adapters.sklearn import IsotonicCalibrator` |
| `llm_ports.adapters.venn_abers` / `.river` / `.optuna` | `learn_kit.adapters.venn_abers` / `.river` / `.optuna` |
| `from llm_ports.adapters.mlflow import MlflowRunLedger, MlflowModelRegistry` | `from learn_kit.adapters.mlflow import ...`, with `namespace="llm_ports"` to keep reading a store written through llm-ports |
| `from llm_ports.adapters.pluggy import load_packs, PackLoad, failed, hookimpl` | `from llm_ports.market import load_packs, PackLoad, failed, hookimpl` |
| `from llm_ports.adapters.pluggy import load_providers, builtin, provider_hookimpl` | `from llm_ports.call.plugins import load_providers, builtin, hookimpl` |
| `load_packs(reg, builtins=[...], entry_points=())` | `load_packs(reg, builtins=[...])` |
| `load_packs(..., pin="a,b")` | hand in only `a` and `b` |
| a pack found by the `llm_ports.market` entry-point group | the host imports it and hands it in as `(name, module)` |
| `PackLoad.dist`, `PackLoad(name, dist, outcome, ...)` | gone; `PackLoad(name, outcome, ...)` |
| `ENTRY_POINT_GROUP` | `GROUP` |
| `@hookimpl(specname="market_actions") def build(): ...` | name the function after the hook: `@hookimpl def market_actions(): ...` |
| `@hookimpl(hookwrapper=True)` / `wrapper=True` | unsupported: a hook is called once, with no chain to wrap; wrap in the host |
| one plugin object handed in under two names | hand it in once |
| a hook with an extra defaulted parameter, `*args`/`**kwargs`, or fewer arguments than the spec (pluggy allowed a subset) | take exactly the loader's arguments: `register_providers(register)`, `market_actions()` |
| `pip install 'llm-ports[market]'` / `[forecast]` / `[sklearn]` / `[mlflow]` | `llm-ports` / learn-kit's extras |

## [1.64.0] - 2026-12-03

### Deprecated

- `adapters.sklearn`, `adapters.venn_abers`, `adapters.river`, `adapters.optuna` and
  `adapters.mlflow` are re-exports of groundwork's `learn-kit` (`learn_kit.adapters.*`, tag
  `learn-kit-v0.4.0`), no longer copies. Importing one warns `DeprecationWarning`, attributed to
  the importer, naming the new home; llm-ports 2.0 removes them. Every name in the fitting
  adapters IS learn-kit's object. `adapters.mlflow`'s `MlflowRunLedger` and `MlflowModelRegistry`
  are learn-kit's classes with the default `namespace="llm_ports"` (and registry experiment
  `llm_ports.registry`), so every tag and artifact path keeps its name and a store written before
  1.64.0 reads unchanged; `ROW_TAG`, `ROW_PARTS_TAG`, `MAX_ROW_JSON` and `MAX_MODEL_JSON` stay.

### Changed

- These five modules now need `learn-kit` installed beside their extra. learn-kit is released as a
  groundwork tag, not on PyPI, and PyPI refuses a direct-reference requirement, so no extra here
  can name it: with only `pip install 'llm-ports[sklearn]'` the import fails, and the message names
  the tag and the learn-kit extra to install. The extras keep their vendor requirements.
- The values they return are learn-kit's and honesty-stats' types: field for field the frozen
  `llm_ports.learn` / `llm_ports.forecast` ones, and `llm_ports.learn.loop.run` and
  `testing.conformance` take them as before, but they are not instances of the `llm_ports` classes.
- Their behaviour suites moved with them; here `tests/adapters/test_moved_ml.py` holds that each
  name is learn-kit's and that the import warns, and the MLflow suite still runs against a real
  server and SQLite under the `llm_ports` namespace.

### Fixed

- `learn.registry`: a `model` whose keys mix types (`{1: "a", "b": 2}`) is a `request_fault`. The
  refusal check serialised it unsorted while the JSON-lines registry writes sorted keys, so
  `JsonlModelRegistry.register` raised `TypeError` (and `MemoryModelRegistry` stored it).
  `testing.conformance.check_model_registry` checks the case under `non_json_never_raises`: the
  conformance suite is TIGHTER, so a third-party registry that refused only plain-JSON failures
  and passed 1.63.0 fails it now (dump with `sort_keys=True` in the refusal check to pass).
- The MLflow suite's "another writer created the experiment first" test now misses on its first
  look, so the race branch it names runs (it found the experiment at once and never did).

## [1.63.0] - 2026-12-03

### Deprecated

- `adapters.pluggy.load_packs` and `load_providers`: finding plugins through an installed
  entry-point group (`llm_ports.market`, `llm_ports.providers`). When `entry_points` is None and
  the group holds an entry point, the loader warns `DeprecationWarning` (attributed to its caller)
  and loads it as before; `entry_points=()` reads none and never warns. A pack from another
  distribution is handed in as `builtins` by the host's own pack loader. The next major reads no
  group (ADR-0056).

## [1.62.0] - 2026-12-03

### Added

- `adapters.http.FailoverTransport` (extra `[http]`): when the primary base is unreachable (a
  connect error or connect timeout, raised before the primary saw the request), re-sends the same
  request to a fallback base read per failover, and calls the REQUIRED `on_failover(exc)` counter
  once. A `FailoverState` shared by one turn keeps every later request of that turn on the fallback
  (`STICKY`). Credential and framing headers (`DROP_HEADERS`) never reach the fallback;
  `rewrite_body` may edit a JSON-object body (a different model name). The primary's path prefix is cut only on a segment boundary; connection-level extensions (`DROP_EXTENSIONS`: `sni_hostname`) are not forwarded. A status, read timeout or
  broken reply from the primary comes back unchanged. Each fallback request carries the `FAILOVER`
  extension (`RESEND` or `STICKY`); `leg(request)` reads it (ADR-0055).
- `adapters.http.RecordingTransport`: opens the consumer's `Session` around every wire request and
  calls `finish(CallOutcome)` exactly once with the status, the reply's `usage` (None when it
  carried none) and the error. A streamed 2xx reply is passed through as it arrives and its
  session is held until the body closes, the read breaks, or `stream_hold_s(request)` passes; the
  outcome carries the stream's last `usage` chunk. Helpers: `phase_bound_s`, `is_stream_request`,
  `body_usage`, `sse_usage` (ADR-0055). A session whose exit raises after the reply is logged as `recording_session_failed` (`SESSION_FAILED`) on both paths and never breaks the call; a caller cancelled while its streamed session opens releases it at once; a stream cancelled mid-read finishes with that error.

## [1.61.0] - 2026-12-03

### Added

- `adapters.langfuse.client.client()` (extra `[langfuse]`): builds the SDK 5 client. Probes the
  server version first (an SDK 5 client against a server older than 4.59 drops every span, so a
  server that reports an older version is refused with `None` and an event; an unreadable version
  builds anyway and says so), gives the SDK a private `TracerProvider` exporting only Langfuse's
  own spans (`is_langfuse_span`), so a GenAI span the consumer's tracing emits is never priced
  twice, and wraps the mask so it never raises (`guarded_mask`, `MASK_FAILED`). `ServerVersion` is
  the async, cached version read for routing by server major (ADR-0054).
- `adapters.langfuse.observations.LangfuseObservationFeed`: the per-call feed on Observations API
  v2, one `Observation` row per generation. A read that fails, or a server without Observations v2,
  is `None` (unknown), never `[]`; an unpriced row is `cost=None`, never `0`. No SDK retries
  (`max_retries=0`): the caller's cadence is the retry.

## [1.60.0] - 2026-12-03

### Added

- `market.capacity.GatewayOracle`: the `CapacityOracle` for a deployment whose whole model plane is
  a gateway. Reads an injected gateway probe (`ports.Health`; `unknown` or a raise is dark, never
  `down`) and the work switch (read on its own: a raise is `work_enabled=None`), folds them through
  `observe`, and calls a REQUIRED `on_flip` hook once per (state, telemetry) flip; a raising hook
  never breaks the reading (ADR-0053).
- `market.capacity.InFlight`: an in-process lease counter for calls holding the local model server
  (`async with gauge.lease()`, `gauge.count`), released on error and cancellation.

## [1.59.0] - 2026-12-03

### Added

- `adapters.litellm_proxy.health` (extra `[http]`): `GatewayHealthProbe` reads a LiteLLM proxy's
  liveliness, diffs `/v1/models` against the names the consumer sends (`required_models`), folds
  in the route-auth probe and a recent fail-open (`recent_bypass`), and returns one cached
  `GatewayHealth` whose `status` is the only alerting field. A dead route nothing sends is named in
  `reason`, never folded into `status` (ADR-0051).
- `adapters.litellm_proxy.routes` (extra `[http]`): `RouteAuthProbe` asks the proxy's free
  `/utils/token_counter?call_endpoint=true` per vendor chat route and judges who counted
  (`judge_count`: `ok`, `keyless`, `auth_failed`, `unknown`; an unmeasured shape is never
  `keyless`). Single-flight per event loop, bounded by its own budget, cached long when every route
  passes and short otherwise; the route selector and the judge are injected. `GatewayConfig`
  carries the base URL and the key as `SecretStr`; every request rides an injected transport.

### Changed

- `adapters.litellm_proxy` is a package; its header readers and `classify_gateway` are unchanged
  and still import no vendor.

## [1.58.0] - 2026-12-03

### Added

- `adapters.mcp.FunctionTools`: typed functions served as MCP tools, each built by the SDK's
  `Tool.from_function` (the same input schema, output schema and structured result as
  `MCPServer.tool()`), each declaring its hints (`READ_ONLY`, `ADDITIVE`, `DESTRUCTIVE`, or its
  own `ToolAnnotations`; none is refused), all behind one `wrap` guard applied at registration
  (ADR-0052).

### Changed

- `adapters.mcp.mcp_server`: `tools` defaults to none; new `functions=`, `instructions=` and
  `**options` (passed to `MCPServer`); a name used twice across `tools` and `functions` is refused.

## [1.56.0] - 2026-12-02

### Added

- `call.roles`: per-role declarations checked against the registered roles. `shadow_gates`,
  `shadow_problems` and `enforced` hold a consumer's shadow-gate table apart from `Role.gates`;
  `refused` says whether a reply (or a raised failure) is an acceptance-gate refusal, matching
  `GATE_PREFIX`, the constant the gate now writes its reason with; `grounding_mode` (typed
  `GroundingMode`), `grounding_problems` and `by_grounding_mode` check a per-role grounding table
  for completeness. The tables stay with the consumer (ADR-0048).
- `grounding.quotes`: `quote_abstain` keeps an extracted item only when its quote, whitespace-
  normalised, is in the source and its value is in the quote by value (`ungrounded_quote`,
  `no_value`, `ungrounded_value`); `keep_grounded` runs a consumer's check over the items, keeps
  the grounded ones and counts every abstain by name, restatements under one key included
  (ADR-0049).
- `rag.metrics.parity_scores`: two embedding spaces' rankings of the same chunk-as-query rows
  scored to `old_hit{k}`, `new_hit{k}` and `agree{k}`, judged with `clears`; and
  `adapters.numpy_knn.exact_neighbours` (new extra `[knn]`, not in `all`): exact cosine
  neighbours, self excluded, ties on row order, normalised in place (ADR-0050).

## [1.55.0] - 2026-12-02

### Added

- `evals.judge.resolve_rules`, `judge_lines`, `render_rule`, `code_checked`, `RulesInvalid`: a
  consumer's judge rules as data, resolved over an `extends:` chain with drops; a duplicate id, a cycle and a drop
  of nothing are refused naming the document; code-checked rules and fixtures never reach the
  rubric (ADR-0047).

## [1.54.0] - 2026-12-01

### Added

- `call.context.SessionHistory`, `sanitize_history`, `replay_block`, `HistoryBounds`: conversation history a
  stateless endpoint needs resent, as a bounded per-session ring (sessions LRU-bounded) and as
  client replay bounded per message, per turn count and in total, roles whitelisted (ADR-0046).
- `call.tools.ApprovalStore`: a single-use, time-limited, size-bounded store for a tool
  proposal awaiting a person, with `approval_staged` / `approval_missing` events carrying a token
  prefix only (ADR-0046).

## [1.53.0] - 2026-12-01

### Added

- `market.capacity`: `Capacity`, `Admission`, the `CapacityOracle` Protocol, the pure `classify`
  ladder (work switch, dark telemetry, server down, gateway, busy; a `local_only` role skips the
  gateway rungs and has no cloud lane), `observe`, `capacity_from` over `ports.Health` (`unknown`
  is dark, never down) and `TransitionLog`. Reason wording is the consumer's (`reasons=`)
  (ADR-0045).

## [1.52.0] - 2026-12-01

### Added

- `market.SpendBook`, `judge_spend`, `SpendVerdict`, `Spend`: a per-category USD cap judged against
  the usage ledger to a named outcome (`under`, `under_lower_bound`, `over`, `unknown`). An
  unreadable ledger, a category missing while the consumer admitted calls for it, and a non-finite
  sum or cap all refuse; a dark read is remembered for a short window (ADR-0044).
- `market.Gate.usd_cap`: the USD cap beside `call_cap`, judged by `SpendBook`, never by
  `GateCache.check`.

## [1.51.0] - 2026-12-01

### Added

- `ports.UsageLedger` with `NameUsage`, `DaySpend` and `LastCall`: what recorded calls cost, read
  back per name and per (day, model, name). Unreadable is `None` (or `LastCall(readable=False)`),
  never `[]` or a zero (ADR-0043).
- `observability.usage_ledger`: the vendor-free folds a ledger read needs to stay honest:
  `full_page`, `priced_cells`, `rollup_names`, `rollup_days`, `newest`, over `LedgerRow`.
- `adapters.langfuse.ledger.LangfuseUsageLedger`: the port over the SDK's Metrics v2 call. Every
  SDK failure (transport, timeout, each non-2xx, a non-JSON or rejected body) is unreadable and
  reported as `USAGE_READ_FAILED`, as is a non-finite value; a page at `row_limit` is
  `USAGE_TRUNCATED`; the request budget
  (`timeout_s=10`, `max_retries=0` by default) replaces the SDK's 60 s / 2 retries.

## [1.50.0] - 2026-12-01

### Added

- `evals.calibration` gold replay:
  - `score_replay(verdicts, gold, abstained=)` scores one replay of a labelled gold set case by case. It is `measured` only when every case reached a verdict or abstained, so it never reports a kappa on a subset. An unanswered case is `could_not_run`, never a fail; an abstention stays out of kappa and shows in `coverage`.
  - `evidence(measured, measured_under=, current=)` reads a stored score as evidence about the configuration live now: `current`, `stale`, `none` or `unreadable` (a malformed score).
  - `trust_from_evidence(ev, floors)` is trusted only on current evidence that clears every floor.
  - New types `ReplayScore` (with `as_dict`) and `Evidence`. ADR-0042.

## [1.49.0] - 2026-12-01

### Added

- `grounding.claims`: comparative claims over a fact table and its baseline. `Claim(subject,
  relation, object)`; `check(claim, facts, prev, near_frac=)` judges one (`above`, `below`, `near`
  now; `crossed_above`, `crossed_below`, `rose`, `fell`, `flipped` since the baseline) and returns
  None or why it is false; `candidates(facts, prev, compare=)` lists the comparisons worth offering
  and `true_claims` keeps those `check` passes, so an output grammar built from them cannot state
  a false comparison. A stale fact is never evidence, and a string is never a number.
  `TRANSITIONS` names the relations that hold only when something changed; `touching` filters
  claims by the ids they name. ADR-0041.

## [1.48.0] - 2026-12-01

### Added

- `call.verified`: ask a role up to `attempts` times for an answer that passes a check, ending
  in a named verdict (`verified`, `rejected`, `gated`, `error`) on a `Verified` result with
  `value`, `attempts`, `reason` and `generated`. It is `call.generate`'s own re-ask
  (`Role.output_retries`), so the attempt count is the call's `retries` plus one, the count every
  generation's trace metadata records; both the budget and the count are per fallback tier. The
  check (`call.Check`, returning `Problem`s) also runs once more on an answer that came back with
  no problems. A `call_path` seam lets a consumer's facade make the call.

## [1.47.0] - 2026-12-01

### Added

- `grounding.FactBook.names()`: the numeric facts by id, the names `derive.recheck(facts=...)`
  evaluates an op over (an id with `:` is not a name an op chain can write).
  `evals.claims.judge_facts(facts)`: a fact book's facts as the judge's `Fact` table,
  `<id> = <rendered>` under the same id. One `grounding.Fact`, three views; no new fields.

## [1.46.0] - 2026-12-01

### Added

- `call.grounded`: one generation followed by prune, render and belt, ending in a named verdict
  (`spoke`, `dropped`, `gated`, `error`) on a `Grounded` result with `retries`,
  `dropped_claims`, `belt_hits`, `reason`, `latency_ms` and `scores()`. Problems that survive the
  re-ask are pruned, never shipped; a belt hit stops the text. `call.settle` is the pure half, and
  a `call_path` seam lets a consumer's own facade over `generate` make the call.

## [1.45.0] - 2026-12-01

### Added

- `grounding.slots` closed-choice output helpers. `literal_of(values)` is a `Literal` over the
  given strings (sorted, deduplicated; empty is a `ValueError`). `union_of(models)` is the one
  model, or a `Union` of several. `capped_str(chars, n)` and `slot_str(ids, n)` are `create_model`
  field definitions that carry the cap both in the pattern and on `max_length`.
  `rag.cite.citation_schema` is built from them.

## [1.44.0] - 2026-12-01

### Added

- **`rag.cite`: a working `Citer`** (ADR-0040). `citation_schema(chunk_ids)` builds the strict
  per-call output type whose `evidence_ids` can hold only the call's ids, with the claim text's
  length cap inside its pattern. `GenerateCiter` is the `Citer` port over `call.generate`: no
  chunks means no call, a validator earns the role's re-asks and its remaining problems are
  reported in `extras["problems"]`, and the parsed output rides in `extras["output"]`.
  `call_path=` takes a consumer's own facade over `call.generate` in its place. A non-`ok` call
  raises `GenerationFailed` with its outcome, `gated` included.
  `verify(items, grounder)` judges each cited claim in a thread and ends `unavailable` on
  `GrounderUnavailable`, leaving the rest unjudged; `cited(answer)` resolves the spans.
- `grounding.slots.capped_pattern(chars, n)`: a character class with its cap inside the pattern.
- `ports.GrounderUnavailable`, the one exception the `Grounder` port names. `adapters.http`
  exports the same class.
- A test that `adapters.fastapi.grounder_app` runs one inference at a time: six concurrent
  `/verdict` requests reach the grounder with at most one inside `verdict`.

## [1.43.0] - 2026-11-30

### Added

- **`prompts.template_environment(loader=None)`**: the sandboxed Jinja2 environment packs render
  in, over any loader, so a consumer's templates that are not packs (a package directory, a
  string) render under the same rules.
- **`market.GateCache.known`** and **`GateCache.forget()`**, **`LastKnown.forget()`**: whether the
  switchboard has ever been read (a consumer starts a refresh before judging, or reports a
  switchboard nobody consulted), and the way back to a fresh process (no gates, never read,
  stale). Before, a consumer tracked "read once" beside the cache by wrapping its read.
- **`adapters.fastapi`** (new extra `[serve]`, not in `all`): `grounder_app(grounder=None, *,
  loader=, model=, on_event=)`, the server half of `adapters.http.HttpGrounder`. One `Grounder` on
  `GET /health` (`ok|loading|failed`, 503 unless ok) and `POST /verdict` (the body `payload` sends;
  503 while loading, 422 on a bad body). The model loads in a thread at startup; a failed load is a
  `/health` verdict and a `grounder_load_failed` event, never a dead process. Inference is one at a
  time under a lock, in a worker thread, so `/health` keeps answering.
- **`grounding.facts`: `Fact` and `FactBook`**, the producer half of `slots` (ADR-0039). A `Fact`
  is one citable value (id, family, source, kind, value, rendered text, time, url) whose id is
  checked against the slot grammar at construction. `FactBook` records facts for one `asof`:
  `fresh_at(source, ts, max_age_s)` writes a `stale:<source>` marker for a missing or old input,
  `num` keeps finite numbers rendered by the caller's formatter, `cat` and `text` skip empty
  values, and `rendered()` is the map `slots.fill` reads. Also exported as `grounding.Fact` and
  `grounding.FactBook`.

### Changed

- `GateCache.check`'s `gate_unread` refusal names the category it refused.
- The `jinja2` floor is now `>=3.1.6`. Earlier releases let a sandboxed template call `list.pop`
  (refused from 3.1.5) and escape the sandbox through `|attr` (CVE-2025-27516, fixed in 3.1.6), so
  the sandbox guarantee holds only from 3.1.6.

### Fixed

- **Templates render in `ImmutableSandboxedEnvironment` (assessment 2.7).** `Pack.render_source`
  renders candidate text a model may have written (a prompt tuner's proposal), and the plain
  environment let a template reach Python internals through attribute access. A template that
  reaches an unsafe attribute or calls a mutating method now raises
  `jinja2.exceptions.SecurityError`. An ordinary template renders byte-equal, so no `content_sha`
  or identity moves; a test pins the equality against the plain environment.
- The number grader reads the whole text input: `generate` and the conversation path grade and
  gate against the system text and the prompt, so a figure stated in the system text is licensed,
  as the law a judge reads already said. The golden board (`board_graders`, `rows_of`) grades
  the same text, so the board and the live call agree. `echo` now also counts a sentence copied
  from the system text: a role gating on `echo` whose reply must repeat a system sentence is
  now re-asked (ADR-0038).
- `grounding.numbers.loose` licenses a spelled number only by the same whole number word in an
  input (or a whole number word it is the tail of), never by letters inside another word: "ten" is
  no longer licensed by "content". A plural licenses nothing: "hundreds" no longer licenses
  "two hundred" (ADR-0038).

## [1.42.0] - 2026-11-30

### Added

- `observability.guarded_events(hook, logger)`, `observability.hook_failed(emit, hook, exc)` and
  the event name `observability.HOOK_FAILED` (`llm_hook_failed`): the one guard for consumer
  callbacks (ADR-0036).
- **`evals.golden.holdout(items, seed=...)`**: the seeded per-stratum split a prompt tuner never
  trains on (`HOLDOUT_SHARE` = 0.2 of each stratum, at least one item). Items are grouped by
  `stratum` (the key and the default stratum are arguments) and drawn in id order, so the same
  seed and ids give the same split whatever order the items arrive in. A test pins the draw itself,
  so a release cannot move a consumer's holdout under it.
- **`grounding.numbers.hole_echo(text, hole=...)`**: the other half of `redact`. Returns the first
  place a model copied the hole back as if it were a figure, or None. For a bracketed one-letter
  hole (`[n]`), the bare letter where a figure stood counts too (`$n`, `Qn`, `nB`, `n%`); a word
  that merely contains the letter does not.
- **`adapters.rapidfuzz`** (new extra `[fuzzy]`, in `all`): `echoes_rubric(text, rubric)` and
  `echo_score`. Is this line the prompt talking rather than a finding? `partial_ratio` of the
  lower-cased line against the rubric, threshold 90 (verbatim spans scored 100 and real findings
  44-77 in the measurement it was lifted from). A line under 20 characters or a blank rubric is
  never an echo, and its score is None rather than 0.

### Fixed

- **A consumer callback that raises no longer breaks the call (ADR-0036).** A raising `on_event`
  (on `Hooks`, any adapter, the tee, evals and market components), `Hooks.on_ok`,
  `Hooks.on_scores` or a generation's `score` is reported as `llm_hook_failed` and the result is
  returned; before, `generate` raised after a paid-for reply, and a chat stream whose hook raised
  at the deadline never yielded `Finished`. A raising `Hooks.admit` refuses the call as `gated`
  (`admit hook raised: ...`). A raising `Hooks.generator_for` ends that tier as an `internal`
  failure with nothing sent, where `generate` raised after the first tier's paid call. A tracer
  that raises on open gets a `NoopGeneration`, reported as `llm_hook_failed` on the logger
  `llm_ports.observability`; a raising tee hook no longer stops later sinks;
  `OtelGeneration.end` always ends its span.
- **A sampler setting the adapter never sends is a warning, not a silent drop (ADR-0037).** A
  top-level key outside pydantic-ai's `ModelSettings` and not prefixed with a model family the
  call may reach (read from the model class, so `openai_*` stays known on any OpenAI-compatible
  provider) (`min_p`, `repeat_penalty`, `typical_p`, `stop`) was dropped before the wire with no
  word. It is now a `CallWarning(kind="unsupported")` that names the known spelling (`stop` →
  `stop_sequences`, `max_completion_tokens` → `max_tokens`) or `extra_body`, which is sent as
  given. Expect new warnings on roles that set such keys at top level.
- **The 5 s connect bound survives a per-call timeout (ADR-0037).** The pydantic-ai adapter set
  `timeout` to the attempt's bound as one float, which replaced the client's connect bound: a host
  that accepts no connection spent the whole attempt. `timeout` is now
  `httpx.Timeout(attempt, connect=min(5, attempt))` for the `openai` and `anthropic` model
  families; any other model (Google's GenerateContent and Mistral refuse the object) is sent the
  attempt's bound in seconds, as before. A request's own `timeout` is kept as given.

## [1.41.0] - 2026-11-30

### Added

- **`ports.measured_tokens(res)`, `ports.strict_sum(a, b)`, `ports.not_the_input(res)`**: the two
  questions a batch producer asks of every `Generated`. `measured_tokens` is `(input, output)` only
  when every request reported usage, else `(None, None)`, so a reply with no usage block is never
  booked as a free call. `strict_sum` adds counts across calls and stays None once any part is
  unknown (`Usage.__add__` sums the requests of one call and is unchanged). `not_the_input` is True
  for `gated`, `unavailable` and a `failure.kind == "internal"`: an outcome that says nothing about
  the item sent, which a batch defers uncharged (`NOT_THE_INPUT_OUTCOMES`).
- **`observability.InFlight`**: a registry of the calls running right now, `track(**labels)` around
  a call and `snapshot()` for a status page (labels plus `elapsed_s`). It is not a sink, so it works
  with every tracer off; an exception or a cancel removes the entry.
- **`observability.TurnClock`**: a streamed turn's caller-side timing. `seen(now)` marks the first
  delivered event (`first_event_s`), and `meta(held)` adds it and `cache_hit_share`
  (`usage_cache_read / usage_input`, None when either is unmeasured) to the metadata a trace hook
  writes as the generation ends.

## [1.40.0] - 2026-11-30

### Added

- **`call.consistency`: self-consistency over n seeds.** `merge` votes field by field over parsed
  samples (pydantic models or mappings): a scalar field keeps a value only when `min_agree` samples
  hold it (every sample by default), else it takes its abstain value and is named in `disagreed`; a
  list field in `sets` keeps the members enough samples hold and is named in `narrowed`; every
  other field is the first sample's. `sample` runs one generation per seed in order and stops at
  the first sample that is not `ok` (a vote needs every sample). `self_consistent` is the two
  together and returns a `Consensus` with the outcome, the vote and every sample taken. The count
  of `disagreed` fields is a per-field confidence signal that needs no labels. Assessment section
  5, item 4.

## [1.39.0] - 2026-11-30

### Added

- **`rag.fuse` and `rag.retrieve.HybridRetriever`: rank fusion and a reference `Retriever`.**
  `rrf` and `fuse` fuse ranked legs by reciprocal rank (k=60, ties in first-seen order, a repeat
  inside a leg counted once). `rerank` reorders a pool wider than k through the `Reranker` port and
  keeps the incoming order, cut to k, on any failure (a non-ok reply, a raising reranker, a reply
  of the wrong length: `failed`) and on a reply whose scores span less than `DEGENERATE_SPREAD`
  (`degenerate`: a broken model, read from the spread so raw logits and 0..1 scores both hold);
  `reorder` is the pure decision. `RerankWatch` counts every rerank by ending and reports a failure
  streak once (`rag_rerank_fallback`, then `rag_rerank_recovered`) and every degenerate reply
  (`rag_rerank_degenerate`). `HybridRetriever(embedder, store, reranker)` embeds the query, asks
  the consumer's store for its legs at pool width, fuses and reranks; a failed embedding sends the
  store no vector so a keyword leg still answers (`rag_embed_fallback`). `retrieve` returns the
  chunks with each stage's ending (`Retrieval`); `search` is the port. Assessment section 3, item 6.

## [1.38.0] - 2026-11-30

### Added

- **`prompts.PackManifest.nullable`**: the index-free output paths (`items[].stop`) where a pack's
  prompt makes None an answer ("else null"). Validated at load (an indexed or repeated path fails
  the manifest). Existing manifests are unchanged, and so are their identities.
- **`call.graders.schema_complete_by_pack(nullable_of)`**: `schema_complete` that reads those paths
  per call off `role.pack`, for a table entry (`{**GRADERS, "schema_complete": ...}`). A dict reply
  has no annotations to read, so a field the prompt makes nullable failed every honest null under
  the built-in entry. A role with no pack, a non-dict reply or a pack with no path scores exactly as
  before; a lookup that raises is a `CRASHED` score.
- `docs/design/ASSESSMENT-2026-11.md`: a functional assessment of the library at 1.37.0. Ranked
  defects and gaps with their evidence, what retrieval offers for citations and what it does not,
  the proposed single grounded-generation path, and the plan. No code changed.

### Fixed

- **`call.graders.echo` no longer reads a URL as prose.** Every http(s) URL in the reply is blanked
  before its sentences are split. Split on `.`, a URL read as sentence fragments of 40 characters
  or more, so a reply that kept the source links its prompt handed it was scored as copying the
  prompt. Prose copied around a URL is still read, and a reply with no URL scores exactly as
  before. Expect `echo` failures to fall on roles whose replies carry their sources' links.

- **`evals.claim_judge.read_verdict` no longer passes an evidence-free verdict (ADR-0035).** On a
  `grounding` question, a `supported` or `derived` verdict with neither a quote nor a fact id is
  `abstained`, where it was `judged`. A judge that answered `supported` to every claim and cited
  nothing passed every case; that case is now `unjudgeable`. A `contradiction` question's
  `consistent` is unchanged. Expect `outcome:abstained` to rise by the share of grounded verdicts
  that cited nothing, and re-measure agreement before relying on the judge's pass rate.

## [1.37.0] - 2026-11-29

### Added

- **`adapters.claude_agent_sdk.AgentSdkChat` (ADR-0034)**: the `Chat` port over the Claude Agent
  SDK's `query` loop. The request's tools are served through `sdk_server` (one `run_tool`
  dispatch), and the SDK's messages become `TextDelta`, `ReasoningDelta`, `ToolCallStarted`,
  `ToolCallFinished`, `StepFinished` and exactly one `Finished`. Only the request's tools may run:
  built-ins off, `allowed_tools`, `dontAsk` and a `PreToolUse` deny hook (`RESERVED` lists the
  options the adapter owns). The SDK keeps the session: the prompt is the last user message,
  `settings` are per-call `ClaudeAgentOptions` fields (`resume`), and the session id is
  `Generated.stamp["session_id"]`. Every ending is a named outcome: a run with no result is
  `malformed_response` (`in_stream` once output started), a CLI exit is `server` with
  `provider_code="exit_code=N"`, and `error_max_turns` is `truncated` / `max_steps`. Usage and cost
  are the result's. It passes `check_chat`.

### Changed

- `adapters.claude_agent_sdk` is a package (`_tools`, `_chat`); its import path and its 1.36 names
  are unchanged.

## [1.36.0] - 2026-11-28

### Added

- **One tool list, every agent runtime (ADR-0033).** `call.tools.run_tool` is the one dispatch for
  a `ports.Tool` call: its timeout, the never-raise error output, the middle cut to the output
  budget, and a per-call hook (`on_call`) that receives a `ToolRun` (name, args, output, duration,
  chars removed, runtime). `mark_untrusted` and `sent_text` build the text a runtime sends.
- **`adapters.mcp` (extra `[mcp]`)**: `mcp_tools(tools)` projects a `Tool` list onto the MCP
  Python SDK's `MCPServer` tools, and `mcp_server(name, tools)` builds the server. `tools/list`
  advertises each declared schema verbatim. Arguments are coerced to their JSON types and a
  missing required one is refused before dispatch, and an optional null is left out. A handler
  failure is an `isError` result, never a protocol error. `on_request(name, context)` sees the
  SDK `Context` of each call.
- **`adapters.claude_agent_sdk` (extra `[agent-sdk]`, not in `all`: the wheel bundles its CLI)**:
  `sdk_tools(tools)` projects the same list onto `SdkMcpTool`, `sdk_server(name, tools)` wraps it
  in the SDK's in-process MCP server, and `allowed_names(server, tools)` spells the
  `mcp__<server>__<tool>` names for `allowed_tools`.
- **`tests/contract/test_moved_parity.py`** checks the frozen copies against their new homes. Every
  public name must exist at its new home, and scores, agreement, FDR, gate verdicts, Platt,
  `HedgeMap` and the pools must give the same outputs for the same inputs. The dev group installs
  both groundwork packages from that one tag, as a dev-only dependency that is never a requirement.

### Changed

- **The pydantic-ai `Chat` adapter dispatches its tools through `call.tools.run_tool`.** The
  error texts, the budget cut and the truncation warning are unchanged.

### Deprecated

- **`learn`, `forecast` and the fitting adapters (`adapters.sklearn`, `adapters.venn_abers`,
  `adapters.river`, `adapters.optuna`) moved to groundwork.** The fit side is `learn-kit`
  (`learn_kit`, `learn_kit.forecast`, `learn_kit.adapters.*`); the scores and `learn.stats` are
  `honesty-stats` (`honesty_stats.forecast`, `honesty_stats.agreement`, `honesty_stats.multitest`).
  Both are released at groundwork tag `learn-kit-v0.1.0`. New code imports them. The copies here
  are frozen at 1.35.0, bug fixes only, and stay importable without a warning until llm-ports folds
  onto the groundwork packages. They stay because `evals` and `adapters.langfuse.labels` speak
  their types, and llm-ports can require neither package: both load numpy, which the core must
  not, and PyPI refuses a direct-reference requirement.

## [1.35.0] - 2026-11-27

### Added

- **`call.graders.is_grounded(text)`**: the grounding test `ungrounded_refusals` applies, public,
  so a caller with a stricter refusal phrasebook of its own (a research loop that also treats
  "cannot confirm" as a punt) applies it only to ungrounded text instead of re-deriving the test.

## [1.34.0] - 2026-11-27

### Added

- **`call.graders.ungrounded_refusals(text)`**: the refusal phrases in a text, or none when the
  text is grounded (it cites a URL and states at least `GROUNDED_MIN_FIGURES` distinct figures
  outside its URLs). Pure; the check a research loop runs on a final answer before accepting it.

### Changed

- **`no_refusal` judges the reply whole through `ungrounded_refusals`.** A grounded reply that
  hedges ("please check the source") now passes; measured on a research loop, the phrases-only
  check flagged 4 of 4 grounded answers, the grounded override 1 of 4.
- **The refusal phrasebook covers the punts it missed**: "I don't have enough/current ...",
  "as of my last update", "unable to find/determine", "I cannot/am not able to determine, find,
  provide", "the search did not return", "no results were found". "Cannot confirm" and "no data
  was available" stay out: a grounded reply says both about a gap.

## [1.33.0] - 2026-11-27

### Added

- **`call.graders.nullish_to_none`, `is_nullish` and `NULLISH`**: the spellings a model writes for
  "no value" inside a string field ("N/A", "none", "tbd", "not stated", ...). `nullish_to_none` is
  a `mode="before"` field validator body: an abstention validates as None, a malformed value still
  fails.
- **`schema_complete(..., nullish=True)`** also counts a nullish string as unanswered. A grammar
  admits `"none"` where the schema meant null, so a parsed reply is not an answered one. The
  default (and the built-in table's entry) scores exactly as before; a schema whose own choices
  include such a word declares that path in `nullable`.
- **`evals.golden` fires an item's `images`** (`(bytes, media type)` pairs) beside the prompt, the
  graded row carries their count rather than the bytes, and a board with any image item drops
  `TEXT_ONLY_GRADERS`, as the live call does.
- Docs: "When the input is an image" in the slots guide (print what you know, keep annotations
  off the data, an image-delivery check as a validator), and ADR-0032: the research scratchpad
  stays first.

### Changed

- The `/rerank` adapter's docstring states two compatibility facts: the score scale belongs to
  the model (raw logits or 0-1; rank, never threshold across models), and llama.cpp batches every
  pair of one request together.
- **The vocabulary gate covers everything published, not only the package.** A second
  `pre-commit` pygrep hook, `no-market-vocabulary`, refuses market terms (exchange symbols, options
  positioning words, a broker name) and the first consumer's repository and host names across
  `src/llm_ports/`, `docs/`, `tests/`, `examples/`, `README.md`, `CHANGELOG.md`,
  `CONTRIBUTING.md`, `CLAUDE.md`, `mkdocs.yml` and `pyproject.toml`. A refused word is bounded by
  letters rather than `\b`, so it is caught inside a snake_case or CamelCase identifier
  (a broker table or client class name) too. Its selftest
  (`tests/contract/test_vocabulary_gate.py`) runs pre-commit's own engine: every line of a planted
  fixture must go red, a list of near-misses must pass, the exclusion may name only that fixture,
  and CI must invoke the hook.
- Tests, examples and the design docs moved to neutral domains: fixtures read revenue, cities,
  river levels and order lines; `docs/design/` and `docs/REDESIGN.md` describe "the consumer
  application" in place of its file map. Every test pins the same outputs it pinned before.

## [1.32.1] - 2026-11-27

### Fixed

- **A 200 with `choices: []` stays `malformed_response` on pydantic-ai 2.75.** pydantic-ai 2.75
  raises a typed `ModelEmptyResponseError` (an `UnexpectedModelBehavior`) for an empty reply, where
  earlier versions raised from inside the provider client. The generator classified the new type
  as the caller's `invalid_output` (not retryable). It now maps to `malformed_response` under
  `unavailable`, retryable, as step 9 of the classification order already promised. The import is
  guarded, so the `>=2.64` floor is unchanged.

## [1.32.0] - 2026-11-27

### Added

- **`evals.claim_judge`: a judge asked one claim at a time** (ADR-0031). `grade(reply, input,
  judge=, policy=)` decomposes the reply, settles in code what it can, asks the judge about each
  remaining claim in its own call, holds every verdict to a quote from the facts and applies the
  ADR-0029 case rule with abstention (`aggregate`, `CaseRuling.counts()`). `Policy` is the
  consumer's field contract (`kind_of`, `material_of`, `question_of`, `pre`, `allowed`).
  `GenerateClaimJudge` renders the consumer's claim pack (`claim_slots`, shared prefix first) and
  calls the consumer's `generate` under a per-question grammar (`verdict_schema`: a closed-set
  value or a stated absence is asked only whether a fact contradicts it). `read_verdict` abstains
  on a quote that is not in the facts and on a `contradicted` with no quote.
- **`evals.decompose`, the pure half.** `leaves` (one claim per JSON scalar at its path, one per
  prose sentence), `facts_from_text` (the Input numbered `F1`, ...), `occurs` (whole words; a
  value of `SHORT` characters or fewer matched as written), `prematch` (rules only `supported`: a
  verbatim `quote`/`extract` value, or a figure the number law licenses), `enums` (allowed values
  per field from a JSON schema, `$ref`-aware).
- Measured before release on one consumer's 31-case gold set and local judge: case kappa 0.10 ->
  0.55 [0.23, 0.87], in-sample (ADR-0031 has the table and why it is not yet a proven gain).
- Example `examples/claim_judge/` and the "Judging claim by claim" section of the claim-grounding
  guide.

## [1.31.0] - 2026-11-26

### Fixed

- **The judge rides the shared wire-retry loop** (ADR-0021). `PydanticEvalsJudge` was the one
  adapter outside `WireRetry`: its model source's SDK retries are 0 by design, so a single 429
  from a one-slot server (`max_parallel_requests=1`) ended the sample as unjudged. Each judge
  request is now sent through `WireRetry`, classified by the shared table (`classify_core`, which
  reads the status off pydantic-ai's error by duck type, so the adapter still imports no other).
  A verdict the judge could not read (`internal`), a refused request and a spent policy are not
  re-sent; a `model_for` source is entered once per try.

### Added

- **`PydanticEvalsJudge(policy=, deadline_s=, extra=, on_event=)`.** `policy` defaults to
  `WirePolicy.default()`, as the generator's does; `deadline_s` bounds one `judge` call including
  its waits (a wait that would end past it is not taken, `llm_deadline_expired`); `on_event`
  receives `llm_wire_retry`. A caller that wants one send passes `WirePolicy.none()`.
- **The `evals` extra carries `tenacity>=9`**, the loop's engine, as `pydantic-ai` and `http` do.

## [1.30.0] - 2026-11-26

### Added

- **`evals.calibration.Floors`: the agreement a judge must show, as one rule.** `min_labelled`,
  `min_kappa` (the point) and an optional `min_kappa_low` (the 95% interval's lower end, read
  beside the point). `readings(agreement)` lists each floor with its value and whether it is met,
  in the order `trust` checks them; `clears(agreement)` is all of them. An undefined statistic
  never clears. A consumer that reads trust off a stored `Agreement` (a learn-loop row, a per-item
  board) calls `Floors.clears` instead of restating the rule beside `trust`.
- **`trust(min_kappa_low=...)`**: the second floor in the same call. The point floor is read
  first; a judge that clears it and misses the low end is untrusted with `(low)` in its reason.
  None (the default) reads one floor, as before.

## [1.29.0] - 2026-11-26

### Added

- **`grounding.derive`: a derived figure is re-checked in code** (ADR-0030). `recheck` reads an
  op chain (`expr = numeric = result`, or a bare comparison), evaluates it in a closed `ast`
  grammar (numbers, names, `+ - * /`, unary signs, `abs`, `sqrt`, `< <= > >=` chains), holds the
  chain to its written result and, given the facts, to them; then judges the shown figure:
  `holds` (the value, a licensed rendering, or within `Tolerance`), `abstain` (inside `band` times
  the tolerance), `breaks`, or `unchecked` (anything code cannot read). `evaluate` is the grammar
  on its own.
- **`evals.settle`: code's ruling on a labelled claim** (ADR-0030). A breaking op makes the claim
  `contradicted`; a holding op confirms a grounded label and never overturns an ungrounded one;
  the figures the number law refuses ride along as `refused`, a hint and never a ruling.

## [1.28.0] - 2026-11-26

### Added

- **`evals.claims`: a judge is measured claim by claim** (ADR-0029). Four claim labels
  (`supported`, `derived`, `not_in_input`, `contradicted`) with a per-claim `material` flag;
  `case_label` fails a case on a material ungrounded claim only. `read_cases` loads gold cases
  from JSON lines of any family carrying the core keys (facts as a list or a mapping, other keys
  kept in `extra`, `rule_aliases` for renamed rule ids), reporting a bad row as a named problem.
  `agreement` scores `(judged, gold)` claim labels per label one-against-the-rest, plus
  `grounded`, each with Cohen's kappa and its 95% interval; `split` assigns train / dev / test by a
  stable hash of the case id; `flips` counts verdicts a reworded prompt changed; `fact_table`
  renders facts as `<id> <text>` lines.
- **`judge.rubric(rules=...)`**: the consumer's inference rules reach the judge as law 5. With
  none passed the rubric text is unchanged.

## [1.27.0] - 2026-11-25

### Added

- **`Role.gates`: a grader can be an acceptance gate** (ADR-0028). A role names which of its
  `graders` decide whether `call.generate` returns the reply. A reply failing a gate is re-asked
  through the validator seam while `Role.output_retries` remain (the caller's own validator runs
  first), with the grader and its reason named to the model. A reply that still fails is returned
  `invalid` (`failure.kind == "invalid_output"`), with `value=None`, reason
  `gate: <grader>: <reason>` and `stamp[call.GATES_FAILED]` naming the gates; the observation ends in error and
  `llm_call_failed` is emitted. `stamp["scores"]` is kept and `Hooks.on_scores` still receives it,
  so a counter of failed graders counts a refused reply as it counted an accepted one. A gate
  whose grader the call drops for its inputs (an image, a web tier) is dropped with it. Empty by
  default: every existing role behaves as before. `call.chat` and `call.stream` are not gated.
  `call.GateProblem` is the problem a gate hands the validator seam.
  - A gate is named by its key in the grader table and matched to its score by position in
    `Role.graders`, so a built-in bound under another key gates as that key.
  - A gate re-ask emits `llm_gate_reasked` and stamps `stamp[call.GATES_REASKED]` (also on the
    observation's metadata): a reply the re-ask fixed still says an earlier one was refused.
  - A tier whose refusal fails over (`invalid_output` in its `fallback_on`) has its scores
    handed to `Hooks.on_scores` before the answering tier's.
  - A gate the grader table does not hold is a `request_fault` before any wire request.
  - A gate dropped with its grader stamps `stamp[call.GATES_DROPPED]` and emits
    `llm_call_warning` (`setting="gates"`) once per process for the role: the reply was not
    checked by that gate, and the result says so.
- **`testing.StubGenerator.reasks`**: the message of every re-ask the stub sent. The stub now
  asks `retry_message` for it, once per re-ask, as the pydantic-ai adapter does.
- **`grounding.numbers.rerenders(run, after, allowed)`** and **`numbers.loose(..., rerender=True)`**
  (ADR-0027): whether a digit run shows ONE allowed value again, coarser. Rounded to the decimals
  it is written with ("0.59" for 0.5918), as a percentage ("75%" for 0.7486), or at a scale
  ("19.8B" or "19.8 billion" for 19813893517). A whole number with no percent sign or scale after
  it is never a rounding, and nothing computed from two values is licensed. A scale letter is a
  capital or `k` ("15m" is a timeframe), and a whole value is never moved to a percentage (a `1`
  is not "100%"). A scale after a run the inputs license as it stands needs an input showing
  that value at that scale: beside a date's `20`, "20B" is named, and "-1.2 billion" passes
  beside "-1.2B", as "about 20B" does beside "19.8B". Off by default. The law is stated once,
  slowly, in `tests/grounding/test_number_law.py`; the reader is held equal to that statement on
  generated replies, and the test fails when a clause is barely generated.

### Changed

- **`call.graders.numbers_from_inputs` licenses a re-rendering of one prompt value**
  (`rerender=True`, ADR-0027). A reply that rounds an input no longer fails; one that invents a
  figure or computes one still does. A consumer counting this grader's failures will see the
  count fall to the replies that carry a figure no single input shows. `grounding.belt`,
  `slots.belt`, `uncited` and `law_text` are unchanged.

### Fixed

- **`numbers.canon` reads a digit run with two points as written.** `1.2.0` became `1.2` and
  `2026.11.20` became `2026.11.2`: a version or a date lost a zero that was never a decimal, so
  an input `1.2.0` licensed a reply's "1.2" in every reader (`grounding.belt`, `slots.belt`,
  `uncited`, `numbers_from_inputs`). Such a run is now licensed only as printed.

## [1.26.1] - 2026-11-20

### Fixed

- **`PydanticEvalsJudge` sends `thinking` spelled for its model.** It passed `Role.model_settings()`
  straight to `LLMJudge`, so a schema 2 role's provider-neutral `thinking: False` reached a
  `chat_template` model (llama.cpp, vLLM) as a key it ignores; the template default (thinking ON)
  spent the whole token budget reasoning and every verdict failed "token limit exceeded before
  any response was generated". The judge now runs the settings through `translate_settings`, as
  the generator's factory does, with the tier's `ModelInfo`. A role whose model override is not
  its tier's model passes through unchanged. `translate_settings` now lives beside `ModelInfo`
  (`llm_ports.call.models`), so the `evals` extra no longer needs the `pydantic-ai` adapter's
  dependencies to reach it; `adapters.pydantic_ai` still exports it.

## [1.26.0] - 2026-11-12

### Added

- **`call.graders.schema_complete(..., model=, nullable=)`: declared answer paths for a dict reply.**
  A strict grammar replies a dict, which carries no annotations, so every None in it read as
  unanswered, including a null the prompt orders ("else null"). Pass the declared output model
  (`model=Out`, its `nullable_paths`), name the paths (`nullable={"items[].stop"}`, for a field
  typed nullable whose prompt still forbids null), or both (joined). A declaration replaces a
  pydantic value's own annotations. Bind it into a table with
  `{**GRADERS, "schema_complete": partial(schema_complete, model=Out)}`. With neither keyword,
  grading is unchanged.

## [1.25.0] - 2026-11-12

### Behaviour changes (read first)

- **The wire capture no longer reads a streamed (`text/event-stream`) 2xx body.** Reading it
  buffered the whole stream before the first event reached the caller. A streamed call's usage
  and finish come from pydantic-ai's own parse of the stream. A JSON body is captured as before.
- **`Backends.aclose()` now closes the `openai_compatible` provider's client.** The factory's
  settings-translating wrapper had no `aclose`, so the close never reached the client it wraps.
- **`generate(counter=...)` and `Role.context`.** A role with `context="check"` or `"trim"` now
  counts its prompt before the wire and can return `request_fault` / `context_overflow` with
  `provider_code="preflight"` and zero generation requests. The default `context="off"` changes
  nothing.

### Added

- **The `Chat` port (ADR-0023).** `ports.Chat` with `chat` and `stream`; `ChatRequest`, `Message`,
  `Part`, `Tool`, `ToolOutput`, and the stream events `TextDelta`, `ReasoningDelta`,
  `ToolCallStarted`, `ToolCallFinished`, `StepFinished`, `Finished`. `Generated` gains `messages`
  and `steps`. `Chat.chat` has a default body (`stream` drained), so an implementation that
  subclasses `Chat` writes only `stream`.
- **`call.chat` / `call.stream` / `call.chat_request_for`**: capability check (`tools`,
  `json_schema`, `vision`), admit gate, cache plan, pre-flight, one trace observation with a child
  span per tool, graders. Events `llm_tool_failed`, `llm_tool_truncated`, `llm_max_steps`.
  `call.TurnOptions` declares the optional keywords both take once (`tools`, `hooks`, `system`,
  `settings`, `metadata`, `max_steps`, `counter`).
- **`ports.Validator[T]` and `ports.RetryMessage`**: named aliases for the `validate` and
  `retry_message` callables, now used by every `Generator` and `Chat` signature. The types are
  unchanged.
- **`adapters.pydantic_ai.PydanticAIChat`** on pydantic-ai's agent loop, sharing the generator's
  wire policy, deadline, limiter, classification and result contract (`AdapterCore`, which now
  also takes `model=` / `model_for=` for both). The
  `openai_compatible` factory builds one per provider (`Backends.chat_for`).
- **Context is measured (ADR-0024).** `ports.TokenCounter` / `Counted`;
  `adapters.http.HttpTokenCounter` (LiteLLM's `/utils/token_counter` shape), built by the factory
  for a model stating `count_tokens` (`Backends.counter_for`). `call.context`: `Budget`, `fit`,
  `TrimPolicy`, `trim`, `cut_middle`, `cache_plan`, `volatile_system`. `Role` gains `context`,
  `trim`, `max_steps`, `tool_output_chars`, `cache_prefix`; `GenRequest` gains `cache_prefix`.
  Events `llm_count_failed`, `llm_trimmed`, `llm_context_overflow`, `llm_count_optimistic`;
  `stamp["count_requests"]` and `stamp["trimmed"]`.
- **Tool spans.** `observability.record_tool` and `PortObservation.tool`; `OtelTracer` opens an
  INTERNAL `execute_tool {name}` child span per tool; `TeeTracer` fans it out;
  `RecordingTracer` records it.
- **Testing.** `testing.StubChat` (plays `Turn`s, really runs the tools), `testing.run_tool`;
  `testing.conformance.check_chat` (eleven cases) and `check_token_counter`, both in `CHECKS`.

## [1.24.0] - 2026-11-12

### Behaviour changes (read first)

- **`PydanticAIGenerator` now retries a failed wire request by default.** Its default policy is
  `WirePolicy.default()`: `rate_limited` 3 tries (0.5 s doubling to 8 s, with jitter, honouring
  the server's `retry-after-ms` / `Retry-After` up to 120 s), and `overloaded`, `server`,
  `timeout` and `transport` 2 tries. `quota`, `auth` and a request-side kind are never retried.
  1.x sent one request; `PydanticAIGenerator(policy=WirePolicy.none())` keeps that. Every
  retried request is an `Attempt` on the result (ADR-0021).
- **A call's timeout is now a wall-clock bound on the WHOLE call.** `generate` starts a
  `Deadline` from the role's timeout and ends the call at it, across the slot wait, every wire
  request, every backoff and every fallback tier; an expiry is `unavailable` with kind
  `timeout` and `phase="total"`. 1.x's timeout bounded each HTTP phase, which a slow trickle
  never tripped.
- **A tier table's `[policies.<name>]` is now validated at load.** A value a `RetryRule` cannot
  hold (an unknown kind such as `quota`, a missing `wait_max_s`, a negative wait) is
  `TableInvalid` naming its path. 1.23.0 stored any table.

- **`gen_ai.system` is no longer emitted** by `gen_ai_span` / `record_gen_ai` (the GenAI
  conventions removed it at v1.37.0 for `gen_ai.provider.name`, which is still set). `SYSTEM`
  stays exported; nothing sets it (ADR-0025).
- **A cancelled or interrupted call now ends its generation**, once, at level `CANCELLED`
  (Langfuse: `WARNING`), with its latency; the `CancelledError` / `KeyboardInterrupt` still
  propagates. 1.x left the generation open.
- **`tracer_trace(provider=)` no longer defaults to `"openai"`**: None takes the tier's provider
  from a schema 2 table, else `"unknown"`.
- **`StubGenerator` runs the re-ask loop**: problems from `validate` (or `Reply.problems`) earn
  `req.output_retries` re-asks and `retries` counts them (1.x always reported 0); a scripted
  `Failure` reports the attempt number as `retries`, not None. A `StubReranker` set to fail
  still answers no documents with `ok`, as the port says.
- **The pytest plugin blocks live requests in any test session where `llm-ports` is
  installed** (entry point `pytest11` `llm_ports`): a request to a non-loopback host over a real
  `httpx2` / `httpx` transport raises `LiveRequestBlocked`. Opt in per test with `@pytest.mark.llm_live` plus
  `--llm-live`; turn the plugin off with `-p no:llm_ports`.
- The observation ContextVar's name is `"llm_feature"` (was `"langfuse_feature"`); the accessor
  functions are unchanged.

### Added

- **`market.prune_mirror`** (with `PrunableMirror`, `MirrorRow`, `PruneReport`): after
  `sync_all`, retires each enabled mirror row whose action the registry no longer declares, via
  the consumer's `retire_action`. A registered row is never retired; a pack that failed to load
  keeps its rows (`market_prune_held`); each retired row is a `market_action_pruned` event and
  `PruneReport.count` is the gauge. Never raises.
- **Wire policy** (ADR-0021): `WirePolicy` (kind to `RetryRule`, plus `max_total_attempts`) and
  `RetryRule`, exported from `llm_ports`, `llm_ports.ports` and `llm_ports.call.resilience`. One
  retry loop (`adapters._retry`, tenacity underneath) is shared by the generator, the embedder
  and the reranker; the provider SDK's retries stay 0. A `Role.policy`, else the tier's declared
  `policy` (`Tier.wire_policy`), else the generator's default applies. `x-should-retry: false`
  ends the retry; a server hint above `retry_after_max_s` stops it with the hint kept.
- **Deadline**: `Deadline(total_s, attempt_s=None, first_event_s=None)` on
  `GenRequest.deadline`; `GenRequest.clocks` reads it (or `Deadline(total_s=timeout_s)`).
  `attempt_s` bounds one request (a retried `timeout`), `first_event_s` the wait for a stream's
  first event. `call.DEADLINE_GRACE_S` is how long after its deadline the facade cuts off a
  generator that ignores it.
- **Fallback**: `generate` walks a role's tier and its `fallback` chain; a failure whose kind is
  in the tier's `fallback_on` hands the call to the next tier with what is left of the deadline.
  `answered.tier` names who answered, `attempts` carries every earlier tier's failure (each
  `Attempt.tier` set), `stamp["fallback_depth"]` how far it went. `Hooks.generator_for` serves a
  fallback tier from another provider's generator. Events `llm_fallback`, `llm_deadline_expired`.
- **Limiter**: the `Limiter` port (`slot(group)`, yields the seconds waited) and the in-process
  `call.resilience.LocalLimiter(slots, default=None, max_wait_s=None)` with
  `LocalLimiter.for_models`. The slot is taken inside the deadline and kept across retries;
  `stamp["limiter_wait_s"]` reports the wait. A wait past `max_wait_s` is `rate_limited` with
  `provider_code="local_limiter"`. `GenRequest.concurrency_group` (the model's `group`, else its
  key) names the slot.
- `PydanticAIGenerator(policy=, limiter=)`, `.stats()` (`clients_built`, `clients_open`,
  `requests_sent`, `calls_in_flight`) and `.aclose()`. `openai_compatible(..., client=)` takes a
  caller's `httpx2.AsyncClient`; without one it builds ONE per event loop and reuses it (1.x
  opened a client per call). It now returns an `OpenAICompatible` (still a `model_for`).
- `Role.stream_internally` / `GenRequest.stream_internally`: the adapter requests a stream and
  assembles it, so a cancelled or timed-out call closes a connection the server can stop on.
- `PydanticAIEmbedder(policy=)`; `HttpReranker(policy=, on_event=)`; `Reranked.attempts`.
- `BuildDeps.policy`, `.limiter` and `.pricer` are typed (`WirePolicy`, `Limiter`, `Pricer`) and
  `OpenAICompatibleFactory` passes them, with `on_event`, to every generator and embedder it
  builds.
- `RetryPolicy.wire()`: the 1.x policy as a `WirePolicy`.

- **`OtelTracer`** (`adapters.otel`, extra `otel`, ADR-0025): the `Tracer` port over
  OpenTelemetry. A CLIENT span `"{operation} {model}"` per generation with the result's usage,
  cost, finish, who answered and `error.type = failure.kind`; given a `meter_provider`, the
  `gen_ai.client.inference.duration` histogram and one counter per measured token kind. Never a
  body, never an env read.
- **`observability.semconv`**: every GenAI attribute and metric name, pinned to
  `semantic-conventions-genai@e6658f1`; `tools/semconv_drift.py` and the weekly
  `semconv-drift.yml` job diff them against HEAD (an issue on drift; exit 2 when it cannot look).
- **`TeeTracer`**: one `Tracer` over several sinks, each isolated; `stats()` per sink
  (started, ended, failed) and a throttled `tracer_sink_failed` event.
- **`observability.record`**: one call records a finished outside call with the same end
  payload `generate` sends.
- **`Generation.end` gains keyword-only `usage_v2`, `cost`, `finish`, `answered`, `failure`**,
  passed only to an `end` that accepts them, so a 1.x `Generation` keeps working. The Langfuse
  adapter sends `cost_details` only when the cost is known (and `metadata.cost_source`).
- **Testing kit**: `Reply.ok` / `Reply.problems` (a `ScriptedReply`), a `StubGenerator` SCRIPT
  (one reply per request; running out or leaving replies is a `ContractViolation`), `FakeClock`,
  and the pytest plugin's fixtures `stub_generator`, `recording_tracer`, `fake_clock`,
  `llm_replay`.
- **Conformance for every port** (`testing.conformance`, now a package): `check_generator`
  (driven by a script; the stub and `PydanticAIGenerator` both pass), `check_embedder`,
  `check_reranker`, `check_tracer`, `check_generation`, `check_pricer`, `check_probe`,
  `check_retriever`, `check_citer`, `check_grounder`, `check_evaluator`, `check_prompt_source`,
  `check_judge`, `check_gateway_reader`, `check_limiter`; `CHECKS` maps every runtime-checkable
  port to its check (a test proves it total).
- **Replay key v2** (`adapters.pydantic_ai.replay`): `key_v2` covers the model, system prompt and
  instructions, the whole message list, the settings and the output schema; `Recorder(version=2)`
  writes `{"version": 2, "entries": ...}` and refuses (`SecretInCassette`) a reply containing a
  bound secret; `replay` reads v1 and v2, a miss names the parts that differ, and
  `ReplayModel.unplayed()` names the entries a run never asked for. A v1 cassette still replays.

### Changed

- `PydanticAIEmbedder(retry=RetryPolicy(...))` runs through the shared loop (`RetryPolicy.wire()`);
  a server's `Retry-After` is now honoured up to `wait_max_s`. `RetryPolicy` is deprecated in
  favour of `WirePolicy`; passing both `retry=` and `policy=` is a `ValueError`.
- The `pydantic-ai` floor is 2.64 (`first_event_timeout`); the `http` extra now carries
  `tenacity>=9` (the reranker's retry loop).

## [1.23.0] - 2026-11-12

### Behaviour fixes (read first)

- **A reply the token ceiling cut is no longer `ok`.** A `finish_reason` of `length` is now
  `truncated` (kind `truncated`) on the success path too, even when the cut text parsed; the cut
  value is kept on the result. `Role.accept_truncated=True` (or `GenRequest.accept_truncated`)
  restores `ok`, with a `CallWarning` on the result (ADR-0020).
- **A caller's bug is no longer a model outage.** An exception raised by the caller's own code (a
  `KeyError` in a `validate` function, a bug in a `model_for`) is now `request_fault` with kind
  `internal`, never `unavailable`: it is not retried, failed over or counted against a backend.
  It is reported as the event `llm_call_internal_error` with its traceback (ADR-0020). Who raised
  decides, so a provider's fault stays `unavailable` as in 1.x: an exception raised inside a
  provider client while it read a response that arrived (a 200 with `choices: []`) is kind
  `malformed_response` (retryable); pydantic-ai's `UsageLimitExceeded`, an application's
  `RunCancelled` and `ConcurrencyLimitExceeded` (the agent's own queue) are `caller_limit` (not
  retryable); a `FallbackExceptionGroup` is its worst member. A caller's configuration is
  `internal` too, with no request sent: pydantic-ai's `UserError` (an output mode the model
  lacks), and an HTTP client's `InvalidURL` or `UnsupportedProtocol` (a base URL such as
  `http://[::1/v1`, `ftp://...` or one with no scheme), which 1.x reported as a retryable
  `unavailable`.

### Changed

- `adapters.pluggy.load_packs` raises `PackLoadError` (an `ImportError`) on the first pack that
  fails, naming the group, the pack and the stage (`import`, `register`, `hook`, `duplicate`,
  `pin`, `pending`). 1.22 recorded the failure and carried on, so a scheduler booted without a
  producer it was meant to run. `load_packs(..., strict=False)` keeps the old record-and-continue
  behaviour for a diagnostic. Entry points now load sorted by name, not in install order, and a
  misspelled hook name fails at `pending` instead of loading a plugin that does nothing (ADR-0022).
- A strict `load_packs` freezes the `ActionRegistry` it loaded into when it finishes, so a
  declaration after the composition root raises `RuntimeError` (declare the process's own actions
  first, or pass them as `builtins`); calling `load_packs` on an already frozen registry raises
  before loading anything. `strict=False` leaves the registry open.
- `market_pack_failed` keeps 1.22's `stage` vocabulary (`PackLoad.stage`: `import`, `validate`,
  `pack`, `join`, plus `pin`) and adds `plugin_stage` in `PluginLoadError.stage`'s vocabulary.
- `ActionRegistry`: re-declaring a held `feature.action` with any spec object other than the
  identical one raises `DuplicateAction` (a `ValueError`) naming both origins, even when the
  metadata is equal. 1.22 replaced the held spec, so an equal declaration with a different handler
  swapped the handler in silently. Re-adding the identical object stays a no-op.
- A `desired_ttl` needs both `cache_table` and `age_col` (the output row its age is measured
  against); without them nothing can judge the TTL, so the declaration is refused at import.
- `GateCache` fails closed until its first successful read: `check` (and `admit`) return
  `gate_unread: ...` for every category, so a boot that forgot `refresh()` refuses instead of
  admitting ungated. `GateCache(..., fail_open=True)` admits instead. Either way, each judgement
  from never-read gates emits `market_gate_unread` (WARNING) with `serving: "closed"` or
  `"open"`. A failed boot read keeps the gate closed until a later `refresh()` succeeds, and the
  cache never reads on its own: call `await gates.refresh()` at boot and on a schedule.
- The `market` extra needs `pluggy>=1.7` (was `>=1.5`).
- `call.providers.build` refuses a secret whose value holds whitespace, a control or a non-ASCII
  character (`TableInvalid` at `providers.<name>.secret`, naming the secret, never its value): no
  header can carry it, and httpx quotes a refused header, value and all, in its error and its
  DEBUG trace. A trailing newline from a secret file is the usual cause.
- `adapters.pydantic_ai.openai_compatible` and `openai_compatible_embeddings` raise `ValueError`
  at construction for an `api_key` that holds whitespace, a control or a non-ASCII character (the
  message never shows the value). 1.22 accepted it and every call then failed with an error, and a
  DEBUG log line, quoting `Bearer <key>`. `build`, the `openai_compatible` kind, these two and
  `HttpProbe` share one validator.
- Every `call.generate` result carries `stamp["tiers"]`, the fingerprint of the tier table that
  routed it (absent only for a hand-built `Tier`).
- **A prompt pack now fails at load where it used to load** (ADR-0026):
  - a template that `{% include %}`s, `{% import %}`s or `{% extends %}` a file not listed in
    `templates` or the new `includes`;
  - a dynamic include whose target cannot be read statically;
  - a pack file holding a carriage return (CRLF or a lone CR);
  - a `graders` list naming the same grader twice;
  - an `includes` entry that is not a relative POSIX path inside the pack (`..`, a leading `/`, a
    drive, a `\`, an empty or hidden segment, or `pack.yaml`), or that resolves outside it.

  Each raises `PromptPackInvalid` naming the file or field. Templates render from exactly the
  manifest's files; nothing else in the pack directory is read. A partial in a subdirectory or
  with any extension (`partials/h.j2`, `rubric.md`) loads once it is listed in `includes`.
- `PackManifest.golden` is resolved **against the pack directory** (it was documented as
  repo-relative in 1.22.0, which nothing read) and must stay inside it.
- `call.graders.GRADERS` is a read-only mapping (`types.MappingProxyType`): assigning into it raises
  `TypeError`. **Consumers must** stop writing into it (`monkeypatch.setitem(GRADERS, ...)` now
  fails) and pass a table instead: `{**GRADERS, "mine": fn}` to `score_all` / `score_one` /
  `board_graders` / `call.Hooks(graders=...)` / `prompts.resolve(registry=)` /
  `evals.golden.resolve_pack(registry=)`. A test that needs the default table changed replaces the
  module global: `monkeypatch.setattr(llm_ports.call.graders, "GRADERS", {**GRADERS, "mine": fn})`
  (`score_one` reads it at call time).
- `Pack.stamp()` gains the key `identity`. The `sha` key, `stamp_str()` and `content_sha` are
  unchanged for every pack, byte for byte.
- `PackManifest.graders` accepts bare grader names (resolved through a registry) as well as dotted
  paths.
- `LangfusePromptSource` re-pushes a mirror whose `config.identity` differs from the seed's even
  when its content sha matches. `get`'s default `label` is unchanged (`production`).
- The `pydantic-ai` and `evals` extras need pydantic-ai-slim / pydantic-evals **2.62** or newer
  (was 2.57): 2.62 is the first release with every `ModelAPIError` category class the failure
  table reads (`ModelAuthenticationError`, `ModelNotFoundError` and `ModelRequestRejectedError`
  arrived in 2.62). Verified against 2.62.0 and 2.66.0.
- `PydanticAIEmbedder`'s retry predicate is `Failure.retryable`: `auth`, `not_found`, `quota` and
  `internal` are no longer retried.
- `Generated.model` is documented as the requested id (deprecated in favour of `answered`);
  `usage` and `finish_reason` are derived from `usage_v2` and `finish`. Their 1.22.0 values are
  pinned by a golden test.

### Added

- Tier table `schema_version = 2` (ADR-0022): `[providers.<name>]` (a registered `kind`, and by
  name only a `base_url` key and a `secret` name), `[models.<key>]` (`call.models.ModelInfo`: wire
  id, provider, `supports` from the closed `Capability` vocabulary, `thinking` style, limits that
  are None when unknown, `slots`, `group`, `self_hosted`, `usd_per_request` as a `Decimal`),
  `[policies.<name>]` (read-only), and per tier `policy`, `fallback` and `fallback_on`. Every
  refusal is `TableInvalid(ValueError)` naming the dotted path. A table without `schema_version`
  loads to the same values as 1.22.0, a `[providers]` or `[policies]` section in it included
  (ignored, as 1.22 ignored it, and named once per load by a `llm_table_ignored` WARNING).
  `Tier.policy` is read-only and hashable (nested tables read as mappings, arrays as tuples), so a
  `Tier` hashes as it did in 1.22. New `Tier` fields (`info`, `policy`, `fallback`,
  `fallback_on`, `table_fingerprint`) and `TierTable` fields (`model_info`, `providers`,
  `policies`, `schema_version`) all default, so 1.x construction is unchanged.
- `TierTable.fingerprint()` and `TierTable.require(role, *caps)`, which proves at import that a
  role's tier and every fallback tier state the capabilities it needs.
- The capability pre-check in `call.generate`: a request whose model does not state `vision`,
  `web` or structured output (`json_schema`, or `json_object` in its place) ends `request_fault`
  with an `unsupported: ...` reason and no wire request. A schema 1 table is not checked, and one
  `llm_call_warning` per process says so; a role that overrides its tier's model id is named once.
- On a schema 2 tier, `Role.model_settings()` sends a provider-neutral `thinking: bool`.
- `call.providers`: `ProviderFactory`, `ProviderRegistry` (a duplicate kind raises naming both
  plugins; frozen after load), `build(table, urls=, secrets=, deps=, factories=)`, which raises at
  boot for an unknown kind, an unresolved URL key or a secret that resolves to nothing, and returns
  `Backends` (`generator_for`, `chat_for`, `embedder_for`, `reranker_for`, `probe_for`, `aclose`).
  `build` emits `llm_backends_built` with the fingerprint and the plugin origins; no secret value
  is logged. `BuildDeps` and `Built` hold typed placeholders (`policy`, `limiter`, `pricer`,
  `chat`) for the resilience, result-contract and chat rows.
- `adapters.pydantic_ai.OpenAICompatibleFactory`, the `openai_compatible` kind (generator,
  embedder per model that states `embed`, probe), and `translate_settings`, which spells
  `thinking` per `ThinkingStyle` (`unified`, `chat_template`, `none`; `none` warns once per model
  as `llm_call_warning` when a role asked to think).
- `ports.Probe`, `ports.Health`, `ports.HealthState`; `adapters.http.HttpProbe` (`GET` one URL
  under a 5 s deadline: `up` with the listed model ids, `down` when unreachable or an error
  status, `unknown` when the probe itself failed or could not send its request, the credential
  was refused (401/403, reason `auth: HTTP <status>`), the endpoint is missing (404/405), or a
  200 body is not a model list; never raises). A `Health.reason` names an exception by its type
  only, never its message, and a secret no header can carry is refused before any request.
- `adapters.pluggy`: `load_providers` for the second entry-point group `llm_ports.providers`
  (hook `register_providers(register)`, marker `provider_hookimpl`, `builtin(name, *factories)`),
  on the same loader as packs; `load_packs(builtins=, pin=, strict=)`; `PluginLoadError`,
  `PackLoadError`, `PluginStage`; `PackLoad.origin`; `packs_loaded(loads)` returning a
  `call.providers.Loaded`; the event `plugins_loaded` (group, names, origins); the conventional
  pin setting names `PACKS_PIN_ENV` and `PROVIDERS_PIN_ENV` (the library reads no environment).
- `market`: `DuplicateAction`, `ActionRegistry(sources=...)` (a `source` id outside it is refused),
  `ActionRegistry.freeze()`, `.frozen`, `.origin(feature, action)`, `add(..., origin=)` and
  `include(..., origin=)`; `KillSwitch(..., registry=)` checks the paused set against the
  registry on every parse; `GATE_UNREAD`; `LastKnown.known`.
- `tests/contract/api_surface.json`: the public `__all__` of every module, snapshotted; a name
  that disappears fails the suite.
- `prompts.byte_sha(parts)`: sha256 over named byte strings, length-prefixed so a re-split, rename
  or reorder never collides. Pinned vectors freeze it.
- `Pack.identity`: `byte_sha` over the manifest's bytes and every file of the closed template set,
  by sorted path. `Pack.files()` lists that set; `Pack.seed()` builds the repo `Seed` a managed
  mirror copies, carrying `content_sha`, `identity` and the manifest's label in its config.
- `PackManifest.includes`, `PackManifest.schema_version` (only `prompts.SCHEMA_VERSION` = 1 loads),
  and `label`, the neutral alias of `langfuse_label` (YAML key and read-only property).
- `LangfusePromptSource(..., label_from_seed=True)` opts in to serving and mirroring under a seed's
  `config["label"]` (the manifest label `Pack.seed()` carries) instead of `get`'s `label`.
- `prompts.resolve(pack, registry=, import_roots=)` and `Pack.resolved(...)`, returning
  `ResolvedPack`: the `output_schema` type imported only from the caller's module roots, each grader
  looked up in a `GraderRegistry` (or a plain mapping), the golden path kept inside the pack
  directory, and `output_schema_sha`. Every miss is `PromptPackInvalid` naming the field.
  `prompts.schema_sha` hashes an output type's canonical JSON schema.
- `prompts.scan(root, registry=, import_roots=)` reports resolution failures beside load failures,
  and `prompts.registry(root, registry=, import_roots=)` raises on the first one, so a mistyped
  grader fails when the registry is built. Without the arguments both behave as in 1.22.0.
  `prompts.served_shas(root, key="identity")` serves identities for `unevaluated`.
- `evals.golden.fire_pack(resolved, role=, generator_for=, ...)`: reads the pack's golden set
  (`evals.golden.read_golden`: a JSON list, an object with `items`, or JSON lines), fires it, grades
  it on the pack's graders and returns a `GoldenRun` stamped with `identity`, `output_schema_sha`,
  the role's tier and model, and the table fingerprint the caller passes. It never raises for a
  golden-set defect: no golden set, no graders, a missing file (the reason names the manifest value
  and the resolved path), an unreadable or empty file, or an item whose slots do not render each
  return `could_not_run` with the reason before anything fires, and emit a `golden_run` WARNING.
  `evals.golden.resolve_pack` resolves with `call.graders.GRADERS` behind the caller's registry.
  The `golden_item` event gains `identity`.
- `Outcome` gains a seventh member, `refused`: the model or its provider declined (a
  `content_filter` finish, an explicit `refusal`, pydantic-ai's `ContentFilterError`).
- `ports.Failure` and `ports.failure(...)`: the failure's `kind` (18 kinds, `FailureKind`), with
  `outcome` and `retryable` derived from it (`OUTCOME_FOR`, `RETRYABLE`), and `retry_after_s`,
  `status`, `provider_code`, `phase`, `in_stream`, `reason`. On `Generated`, `Embedded` and
  `Reranked` as `failure`; the 1.x `reason` is derived from it (ADR-0020).
- The result contract (ADR-0019): `Usage` (inclusive buckets: `input`, `output`, `cache_read`,
  `cache_write`, `reasoning`, `requests`, `unmeasured`, `details`; unknown is None), `Cost`
  (`usd` as a `Decimal` or None, `source`, `priced_model`, `reason`), `Answered` (who answered:
  the body's `model`, the gateway's `deployment`, `response_id`), `Finish` (`unified`, `raw`),
  `CallWarning`, `Attempt`. `Generated` gains `usage_v2` (summed over every request of the call),
  `cost`, `finish`, `answered`, `attempts`, `warnings`, `failure`; `Embedded` gains `usage_v2`,
  `cost`, `answered`, `failure`; `Reranked` gains `answered`, `failure`.
- The `Pricer` and `GatewayReader` ports, and `PydanticAIGenerator(pricer=, gateway=, extra=,
  on_event=)`, `PydanticAIEmbedder(pricer=, gateway=, on_event=)`. Cost precedence: the gateway's
  cost header, then the pricer, then unknown. A cost never fails a call: a refused cost header, a
  custom `GatewayReader` that raises, or a sum that overflows leaves the gateway cost unknown and
  emits `llm_gateway_header_invalid`.
- `adapters.genai_prices.GenaiPricesPricer` (new extra `[prices]`, `genai-prices>=0.2.3`, also in
  `[all]`): prices a call from genai-prices' dated table, with per-request `overrides` for a
  self-hosted model; an unknown model is `Cost(None, "unknown", reason="unknown_model")`.
- `adapters.litellm_proxy` (no extra, no vendor import): reads a LiteLLM proxy's cost, deployment
  and attempt headers (a `GatewayReader`), and `classify_gateway` names a spent budget or quota 429
  `quota` (never retryable) while a parallel-limit 429 stays `rate_limited` with its wait. A cost
  header outside 0 or [`COST_MIN_USD`, `COST_MAX_USD`) = [1e-12, 1e7) dollars is implausible and
  treated as absent; a signed zero is 0.
- The shared classification table `adapters._classify.classify_core` (exported from
  `adapters.pydantic_ai` with `WireFacts`, `Classifier`, `kind_for_status`, `retry_after_s`,
  `is_context_overflow`, `raised_in_provider`, `PROVIDER_MODULES`, `CALLER_CONFIG_ERRORS`, `worst`,
  `SEVERITY`), used by
  the generator, the embedder and the HTTP reranker; and
  `adapters.pydantic_ai.classify_failure`, `openai_finish`, `OPENAI_FINISH`, `parse_usage`,
  `WireReply`.
- Events: `llm_cost_unknown` (once per model per process), `llm_usage_unmeasured`,
  `llm_pricer_failed`, `llm_gateway_header_invalid`, `llm_call_internal_error`. The
  `llm_call_failed` event carries `kind`; the call's observation metadata carries the kind, the
  cost and its source, who answered, the unified finish, the attempt count and every usage bucket.
- `testing.Reply.failed(kind, **detail)`: a `StubGenerator` reply function returns it (or a
  `ports.failure(...)`) to fail a call with that kind. `testing.Reply` is now a `Protocol` with the
  same call shape, so any function that was a `Reply` still is. The stubs fill `failure` and
  `answered`; `StubGenerator(model=)` (default `testing.STUB_MODEL`) is the model it reports as
  having answered, never the request's id.

### Fixed

- `adapters.langfuse.tracer.usage_details` no longer books an unreported side as 0: only the
  measured sides are sent.


## [1.22.0] - 2026-11-11

### Added

- `llm_ports.market`, the declaration side of a capacity-driven work market (ADR-0018):
  `ActionRegistry` with the `action(...)` decorator and `ActionSpec`, which refuse at import an
  action with none of `desired_ttl`, `cadence` or `max_silence_h` (and a malformed interval, an
  unknown silence clock, a negative lane, a non-positive weight or cost); `KillSwitch`, the
  operator's paused `feature.action` set read from a setting the caller names; `GateCache` and
  `LastKnown`, cached control reads that serve the last known value on a failed read, with
  `GateCache.admit` usable as `call.Hooks.admit`; `ActionMirror` and `sync_all`, the store copy an
  operator tunes. Every component reports through an injected `on_event` hook.
- `adapters.pluggy.load_packs` (extra `[market]`): action packs from other distributions, listed
  under the `llm_ports.market` entry-point group, validated by pluggy and joined all or nothing;
  each entry point ends `ok`, `failed` (with its stage) or `blocked`.

## [1.21.0] - 2026-11-09

### Fixed

- `adapters.gepa.optimize` no longer spins on a dead reflection model. GEPA logs a failed
  reflection and starts the next iteration, so `raise_on_exception` never sees it, and a caller
  whose evaluator caches spends no budget: a reflection model out of daily quota was called every
  few seconds for hours. `max_reflection_failures` (default 5) consecutive failed `reflect` calls
  now stop the search as `Unavailable` naming the last error, through GEPA's own `stop_callbacks`.

### Added

- `optimize(timeout_s=...)`: a wall-clock bound (GEPA's `TimeoutStopCondition`);
  `Optimized.stopped` is `"timeout"` when it ended the search, else `"budget"`.

### Changed

- Releasing is the version-bump PR alone: `tag-version.yml` (ci-kit's `ci-version-tag`) tags
  `vX.Y.Z` at the bump commit when it merges and dispatches `release.yml` on the tag; a daily run
  re-dispatches a tag whose release never ran and fails when a release left its GitHub release or
  PyPI files missing. `release.yml` and `ci.yml` read `github.ref_type` instead of the event, so a
  dispatched tag run is a release, not a dev upload, and the docs site deploys only from the newest
  release tag.

## [1.20.0] - 2026-11-09

### Added

- `adapters.gepa` (extra `[gepa]`, in `all`): `optimize(seed, train, val, evaluate=, reflect=)`
  runs GEPA reflective prompt evolution over a caller's batch evaluator (`Rollout(output, score,
  feedback)` per item) and reflection callable, and returns `Optimized | Insufficient |
  Unavailable`. `Optimized.improved` compares the best candidate to the seed on the validation
  items. GEPA swallows a failed reflection, so `optimize` counts them: every call failing is
  `Unavailable`, some failing is `Optimized.reflection_failures`. GEPA's log lines are kept on the
  outcome, never printed. `RolloutAdapter` is the `GEPAAdapter` underneath.
- `adapters.optuna.dashboard_app(storage)` / `serve_dashboard(storage, host=, port=)` (extra
  `[optuna-dashboard]`): optuna-dashboard over any Optuna storage, a `SqlJournal` table included,
  on demand and bound to loopback by default.

## [1.19.0] - 2026-11-08

### Added

- `forecast.skill`: `brier_skill(obs, fct, ref, clusters=None)`, a voice's Brier skill over a
  per-event REFERENCE forecast (a symbol's base rate, a prior) on the pairs both scored, with a
  seeded cluster-bootstrap interval (events sharing a day's tape resample together). `Score`'s
  `brier_skill_score` stays skill over climatology. Returns a `Skill` (exported from
  `llm_ports.forecast`). Standard library only, like the rest of `forecast`.

### Fixed

- `release.yml`: the PyPI upload uses `skip-existing`, and a follow-up step fails the job unless
  PyPI lists every built file. v1.18.0 shipped its wheel but not its sdist (PyPI refused the
  sdist's attestation with "Failed to refresh TUF"), and a rerun could not recover because it
  failed first on the wheel that had already uploaded. Now a rerun uploads only the missing files.

## [1.18.0] - 2026-11-08

### Added

- `forecast.score`: `mce(curve)`, the largest bin gap of a reliability curve, and
  `decompose(curve)`, Murphy's decomposition of the Brier score into `reliability`,
  `resolution` and `uncertainty` (a `Decomposition`, exported from `llm_ports.forecast`). It is
  exact on a curve over cells that each forecast one rate. Consumers that hand-rolled the
  decomposition beside `reliability()` and `ece()` can now take all three from the core.

## [1.17.0] - 2026-11-08

### Added

- `forecast.platt`: `PlattCalibrator`, a `Calibrator` that fits `sigmoid(a * logit(p) + b)` by
  ridge-stabilised Newton steps with the standard library, and `Platt`, the fitted map (applied
  and stored as JSON without a fitting library). A fitted slope `a <= 0` inverts the voice's
  ranking, so the fit is refused (`insufficient_.reason` starts `inverted slope`) and the
  values are kept in `fitted_`.

## [1.16.0] - 2026-11-08

### Added

- `evals.golden`: a golden item may carry `user`, and then fires as a system and user pair (the
  rendered pack as the system prompt, `user` as the prompt), the shape of a producer whose fixed
  instructions ride as the system for the prefix cache. `slots` is optional for a pack with none.
  `fire_one`'s result names the `system` it sent (empty for a slotted item, which still sends
  none, so a consumer facade with no `system` keyword keeps working).

## [1.15.0] - 2026-11-08

Seams for bigger ML engines (ADR-0016): every addition is optional, so no consumer changes.

### Added

- `learn.Written.ref` and `learn.LedgerRow.ref`: the id a backend gave what it wrote (not part of
  equality). `MemoryRunLedger` and `JsonlRunLedger` mint a UUID per row and read it back, so
  `Run.recorded.ref` links a run to whatever it produced.
- `learn.Fit.artifact_uri`: where a model too big for `model` lives; `loop.run` records it in the
  row as `learn_artifact_uri` (reserved), only when set.
- `learn.ModelRegistry` port (`register`, `set_alias`, `by_alias`, `get`; versions from 1 per
  name, aliases move) with `ModelVersion` and `VersionRead`, and `learn.registry`:
  `MemoryModelRegistry` and `JsonlModelRegistry` (an append-only event log). An `artifact_uri`
  or `run_ref` of the wrong type, or a `version` that is not an `int` (`Written.ref`'s string
  passed back, a `bool`), is a `request_fault`, never a raise.
- `testing.conformance`: `check_run_ledger`, `check_example_store`, `check_model_registry` and
  their broken-storage checks (`check_unavailable_run_ledger`, `check_unreadable_example_store`,
  `check_unavailable_model_registry`), raising `ContractViolation` naming the broken invariant.
  Every in-repo backend passes them.
- `adapters.mlflow` (new extra `[mlflow]`: `mlflow-skinny`, SQLAlchemy, Alembic):
  `MlflowRunLedger` (one MLflow run per row; scalar params and numeric metrics logged, the whole
  row as JSON split over run tags, read back from the search result with no artifact store) and
  `MlflowModelRegistry` (MLflow model versions and aliases; a version with no `artifact_uri` gets
  a backing run as its source; a `runs:/<id>/...` URI passes its run id, as a server requires).
  The ledger matches a row's own kind, so prefixes whose experiment names collide never
  cross-read, and refuses a subject over 8000 characters (MLflow would cut its tag). Both pass the conformance suites against a real `mlflow server`
  and a local SQLite store, write nothing to stdout or stderr, and are safe to share between
  threads. Full `mlflow` is a dev dependency only, for the server tests.
- `learn.Run.as_dict()` (a run as plain fields, for an admin endpoint's response) and
  `learn.failed(run)`: red when nothing was measured (`could_not_run`), the ledger row did not
  land, or `apply` raised; `fail` and `insufficient` stay green.
- Guide `docs/guides/ml-engines.md` and example `examples/ml_engine_seams.py`.

## [1.14.0] - 2026-11-08

### Added

- `adapters.optuna.SqlJournal` and `journal_storage(engine, table, create=)`: an Optuna journal
  backend on one SQL table `(n bigint primary key, log text)` the caller owns, schema-qualified in
  every statement. Appends are gapless across processes (the primary key fails a racing append,
  which retries from the new end). For PostgreSQL behind a transaction-mode pooler, where Optuna's
  RDB storage cannot be pinned to a schema (its tables follow the session search path and its
  Alembic check reads the default schema).

## [1.13.0] - 2026-11-08

### Added

- `forecast.walk`: `Event` (`x`, `forecast_time`, `resolve_time`, `resolution`) and
  `walk_forward`, a combiner replayed in forecast-time order that hears each outcome only at its
  resolve time and returns one probability (None = abstained) per event; `holdout_start` (the
  time split) and `compare` (several combiners scored on the same resolved, answered events).
- `forecast.PriorPool`: wraps any `Combiner` with a prior voice; shrinks the combined log-odds
  toward the prior's (`shrink`), extremizes (`alpha`), and answers with the prior while the inner
  combiner abstains.
- `forecast.BestVoice`: the best-single-voice baseline, online (lowest running Brier score among
  the voices that spoke, once each has `min_n` outcomes).
- `adapters.optuna.tune` (extra `[optuna]`, also in `forecast`): a seeded TPE search over a
  combiner's parameters whose objective is the walk-forward Brier score on the train split
  (abstention scored as 0.5); the best parameters are replayed over every event and scored on the
  holdout only. Returns `Tuned`, `Insufficient` or `Unavailable`, never raises; the study goes to
  any Optuna storage. Rationale: ADR-0015.

## [1.12.0] - 2026-11-08

### Added

- `LangfuseExampleStore.put` relays a person's label: a `human` example with `by` naming the
  person is written as `label-<role>` against the role's categorical score config (created when
  missing), keyed by the person, and the reply's annotation-queue item is marked `COMPLETED`
  (`labels.COMPLETED`). A consumer's own label surface feeds the same store, `coverage` and
  `agreement` as the annotation UI. Rationale: ADR-0014.

### Changed

- `put` refuses a `human` label with an empty `by` (was: every `human` label) as a
  `request_fault`; an `outcome` label is still refused.

## [1.11.0] - 2026-11-07

### Added

- `llm_ports.forecast`, standard library only: `Forecast` and `Resolved` (Metaculus / Good
  Judgment, schema.org `Claim` / `ClaimReview` and W3C PROV field names; `resolution` is
  `yes` / `no` / `annulled`); `score(obs, fct)` (`brier_score`, `log_score`, `brier_skill_score`,
  `overconfidence`; scoringrules' names and argument order), `reliability` and `ece`; the
  `Calibrator` port (the scikit-learn estimator protocol: `fit(X, y)`, `predict_proba(X)`,
  `get_params` / `set_params`) with `Insufficient` and `PiecewiseLinear` (a fitted monotone map,
  JSON round-trip); `HedgeMap`, a scikit-learn estimator for the probability each source's hedge
  word has earned (beta-binomial shrinkage toward the word's pooled rate); the `Combiner` port
  (River's `learn_one(x, y)` / `predict_proba_one(x)`) and `LogitPool` (equal-weight log-odds
  pool, optional extremizing). A `forecast-standalone` import contract keeps it liftable.
  Rationale: ADR-0013.
- Adapters, one extra each and grouped as `forecast` (not in `all`): `adapters.scoringrules`
  (`brier_score`, `interval_score`, `crps_normal`), `adapters.sklearn.IsotonicCalibrator`
  (optional `sample_weight`), `adapters.venn_abers.VennAbersCalibrator` (small-n, with a
  `(p0, p1)` bracket from `predict_interval`) and `adapters.river.RiverLogitPool` (online
  logistic logit pool with silent-voice flags).
- The forecasts guide and `examples/forecasts.py`.

### Changed

- The coverage floor rises to 97.9%.

## [1.10.0] - 2026-11-07

### Added

- `llm_ports.evals.calibration.trust` and `Trust`: whether a judge's verdicts may act, from its
  agreement with human labels (at least `MIN_LABELLED` pairs, kappa or its interval's lower end at
  `MIN_KAPPA`) and its seeded-bad replay. Never raises; a judge with no labels, or a replay row it
  cannot read, is untrusted.
  Rationale: ADR-0012.
- `llm_ports.learn.stats.kappa_ci` (Fleiss-Cohen-Everitt 95% interval, `Z95`) and
  `Agreement.kappa_low` / `kappa_high`, filled by `examples.agreement`.
- `llm_ports.learn.examples.pairs`: per topic, the `(measured, reference)` pairs behind
  `agreement`, optionally for one labeller (`by`, one judge model), so a caller pools them.
- The trace port's `score` takes an optional `metadata`, stored on the score (Langfuse adapter,
  `PortObservation`, `RecordingTracer.score_metadata`), so a judge label records its model.
- The learning-loops guide maps predict / resolve / score / consume onto the loop stages and
  shows a judge earning trust; `examples/learning_loop.py` runs the consume step.

## [1.9.1] - 2026-11-07

### Fixed

- `llm_ports.adapters.langfuse.labels`: label score names are `label-<role>`, `label.model-<role>`
  and `label.judge-<role>`. The `:` spelling is not a valid Langfuse score-config name, so the
  first `enqueue` for any role failed with a 400 and created no queue. Reads accept both spellings,
  so scores already written under `label.judge:<role>` stay readable.
- A role whose label name Langfuse would refuse is now a `request_fault` from `enqueue` and `put`
  before any write (new `CONFIG_NAME`), and an `unavailable` reason carries the server's own
  validation message instead of only the status code.
- `examples` splits its score-name filter into `NAMES_PER_READ` names per request, so the query
  string stays bounded as roles grow. Rationale: ADR-0011.

## [1.9.0] - 2026-11-07

### Added

- `llm_ports.adapters.langfuse.experiments.seed` and its result `Seeded`: write a golden set into a
  Langfuse dataset, creating it when missing. An item's id is the caller's or `input_id(input)` (a
  SHA-256 of the canonical JSON), and Langfuse upserts by id, so a re-seed rewrites rather than
  duplicates. A failed write is an `invalid` outcome naming the shortfall; an unreadable dataset is
  `unavailable`. Never raises.

## [1.8.0] - 2026-11-07

### Added

- Two built-in call graders in `llm_ports.call.graders`, for research (web-fetching) tiers:
  `cites_url` counts the distinct http(s) URLs in the reply's string fields and passes at one or
  more; `no_refusal` counts stock ungrounded-refusal phrases ("I don't have real-time access",
  "as of my training", "please consult ...") and passes at zero. Both are in `GRADERS`, so a role
  names them by string.
- `WEB_ONLY_GRADERS` (`{"cites_url"}`): `graders_for_inputs` drops them for a call without
  `web=True`, the mirror of `TEXT_ONLY_GRADERS`, so a text-only call is never failed for citing no
  pages.

## [1.7.0] - 2026-11-07

### Added

- `llm_ports.evals.labels.LabelQueue.queued(topic)` and its result type `Queued` (`pending`,
  `done`, `seen`, a named outcome): what a topic's review queue already holds, so a scheduled draw
  can skip it and bound the backlog. `LangfuseExampleStore.queued` reads the role's annotation
  queue items (paged); a role with no queue reads empty and creates nothing.

### Changed

- `LangfuseExampleStore.enqueue` skips a reply the queue already holds (pending or done) and
  returns how many were newly queued, so re-running the same deterministic draw adds no duplicate
  items. A custom `LabelQueue` implementation now also needs `queued`.

## [1.6.0] - 2026-11-07

### Added

- `llm_ports.evals.labels`: labelled model replies on the learning-loop core. A label is a
  `learn.Example` on topic `llm:<role>` (`topic`, `role_of`); `draw` picks which unlabelled
  production replies to queue for a human, closing each role's `learn.examples.coverage` gap and
  stratified by the judge's verdict; `label_of` turns any `Judge`'s verdict into a `model` or
  `judge` example (never `human`); `LabelQueue` is the port a review surface implements.
- `llm_ports.adapters.langfuse.labels.LangfuseExampleStore`: a `learn.WritableExampleStore` and a
  `LabelQueue` over Langfuse scores (`label:<role>` human, given in the annotation UI;
  `label.model:<role>` and `label.judge:<role>` written by `put` under a stable id) and one
  annotation queue per role, created on first use.
- `llm_ports.adapters.langfuse.experiments`: `run` and `record_rows` record a graded evaluation as
  a Langfuse dataset experiment; a run that graded fewer items than it was handed is `invalid`.

## [1.5.0] - 2026-11-07

### Added

- `llm_ports.learn`: the learning-loop core, standard library only (ADR-0010). `Clause` (with a
  `role`: `bar`, `floor`, `veto`), `Verdict` (`pass | fail | insufficient | could_not_run`, every
  clause kept, `blocking`), `Example` (a label from a `human`, `model`, `judge` or `outcome`) and
  `LedgerRow`. `gate`: `at_least`, `at_most`, `equals`, `check`, `decide(gate, clauses,
  unevaluated=)`, `could_not_run`. `loop.run(loop, ledger)` drives a `Loop`'s `evidence`, `fit`,
  `clauses` and `apply` and records exactly one row per run under `learn_verdict`, never raising;
  `loop.record` records a gate run outside a loop. `examples`: `coverage`, `agreement`,
  `few_shot`. `stats`: `cohen_kappa`, `gwet_ac1`, `bh_fdr` (Benjamini-Yekutieli by default).
  `stores`: `MemoryRunLedger`, `JsonlRunLedger`, `MemoryExampleStore`, `JsonlExampleStore`,
  `union`. Guide `docs/guides/learning-loops.md`, example `examples/learning_loop.py`.

### Changed

- `evals.calibration.cohen_kappa` and `gwet_ac1` now live in `learn.stats` and are re-exported
  unchanged.

## [1.4.0] - 2026-11-06

### Added

- `llm_ports.evals.judge.JudgeLane` and `Sample`: run a sampled judge as background tasks off the
  caller's await path. `start(role, prompt, result, mod=, run=, eligible=, seen=)` draws the reply
  (`should_sample`), reads what the call saw, and schedules the consumer's `run(sample)` in a fresh
  `contextvars.Context`, holding a strong reference until it finishes; `pending()` and `drain()`
  serve shutdown and tests. Events `<name>_sampled|_seen_failed|_sampler_failed` go to `on_event`
  (the stdlib logger by default). Merged into `evals.judge`: there is still one judge module.
- `llm_ports.evals.golden`: golden-set evaluation of a prompt pack. `fire(items, role=, pack=,
  source=, output=, generator_for=, generate=)` renders each item's slots through the pack and
  fires it through the call path (never raises for a model or wire failure); `rows_of`,
  `monitors`, `grade(rows, role=, extra=)` (the role's call graders plus extra row graders on one
  `Evaluator` board) and `citations_resolve(cited, known)`.
- `llm_ports.evals.calibration`: calibrate a judge in both directions. `cohen_kappa` and
  `gwet_ac1` over binary `(judge, human)` pairs (None where undefined); `seed_placeholder` and
  `seed_figure` build seeded-bad replies a judge must fail; `tally` and `verdict` read a replay of
  good samples beside their seeded copies (exit codes `CALIBRATED`, `FINDING`, `BLIND`).
- `llm_ports.adapters.pydantic_ai.replay.recording(make)` and `recorder(make)`: a generator plus
  the list (or dict) its raw attempts land in, so a golden run records every attempt.

## [1.3.0] - 2026-11-06

### Added

- `llm_ports.grounding.numbers.shorten(text, width, placeholder="…")`: cut a text for display on
  a word boundary, never inside a digit run. When the first word alone is too long the hard cut
  steps back to the start of any number it would split, so a shortened "25bp" can never read
  "2…". Every digit run in the result is a whole digit run of the input. Pure, no I/O.

## [1.2.0] - 2026-11-06

### Added

- `llm_ports.call.resilience`: `RetryPolicy` (tries per request, backoff start and cap) and
  `FailureBudget` (a long run's per-item outcomes; `exhausted` after `max_consecutive` failures in
  a row, or a failure rate above `max_rate` once `min_attempts` items were tried). Pure, no I/O.
- `PydanticAIEmbedder(retry=RetryPolicy(...))` re-sends ONE request that failed `unavailable`
  (timeout, refused, 5xx) with exponential backoff (tenacity, now in the `pydantic-ai` extra); the
  batches that landed are not redone, and `request_fault` / `gated` are never retried. Default
  None: each request is sent once, as in 1.1.0.
- `Embedded.retries`: the requests re-sent during the call, on success and failure alike.

## [1.1.0] - 2026-11-04

### Added

- `openai_compatible` takes `profile=` (a pydantic-ai `ModelProfileSpec`) and `settings=`
  (model-level `ModelSettings`) and passes both to the `OpenAIChatModel` it yields, so a caller can
  move an agent whose output type it does not construct onto native structured output without
  rebuilding the model on the builder's client. Both default to None; with neither given the model
  is built exactly as in 1.0.1.

## [1.0.1] - 2026-11-03

### Fixed

- `openai_compatible` and `openai_compatible_embeddings` hand pydantic-ai's OpenAI provider an
  `httpx2.AsyncClient`, so pydantic-ai 2.65's `PydanticAIDeprecationWarning` (a legacy
  `httpx.AsyncClient` on an OpenAI-compatible provider, removed in pydantic-ai 3) no longer fires
  on every call. `transport=` still takes a legacy httpx transport, bridged onto the httpx2
  client; it now also takes an httpx2 one. `classify` maps an `httpx2.HTTPStatusError`.
  (ADR-0009)

### Changed

- The `pydantic-ai` extra names `httpx2>=2.12` (already installed by the OpenAI SDK). The default
  transport under both builders is httpx2's, which verifies TLS against the OS trust store instead
  of `certifi`.
- pytest fails on a `DeprecationWarning` or `UserWarning` raised at a call this package makes.

## [1.0.0] - 2026-11-03

The first stable release: the API of 1.0.0rc1, unchanged. From here the public surface (every
name without a leading underscore, `__all__` per package) is covered by semantic versioning.

### Changed

- Development status is Production/Stable; the README installs without `--pre`.
- No change was needed here to adopt rc1 in its first consumer.

## [1.0.0rc1] - 2026-11-03

### Added

- A documentation site (mkdocs-material + mkdocstrings, `mkdocs.yml`): concepts, a guide per
  example, an API reference page per subpackage generated from the docstrings, the ADRs and this
  changelog. The new `docs` CI job builds it with `--strict`; a release tag deploys it to GitHub
  Pages.
- `examples/`: named outcomes as a fallback `match`, grounded prose with slots, a prompt pack,
  the print gate, a judge and an adversary, chunk/embed/score, OpenTelemetry spans (all
  network-free), and an OpenAI-compatible endpoint (run when its env vars are set). Each asserts
  its claims; `tests/examples/` runs them, and every Python block in the README and docs, on every
  `pytest` leg.
- Strict typing: `mypy --strict` over the package and `pyright --verifytypes` at 100% (the public
  surface fully typed), run by the new `types` CI job. `CaptureLike` members are read-only
  properties, so any capture with those attributes satisfies it; `StubEmbedder` and `StubReranker`
  take `fail: Outcome`; `PackManifest.model_config` is a `ClassVar`.
- CI: `vulture` (dead code) in `lint`; the `core-only` job (the core with no extra, then with
  `http` only).
- Releases publish to PyPI through trusted publishing (no stored token), with PEP 740
  attestations; a tag still attaches the wheel and sdist to a GitHub release, independently of the
  upload. A manual run of `release.yml` uploads a `.devN` pre-release as the dry run.
- Package metadata: project URLs, classifiers and keywords.
- CI: `actionlint` over the workflows; `ci.yml` is callable (`workflow_call`), and a release runs
  all of it before building.

### Changed

- The README is rewritten for a first reader: the one idea, a 30-line quickstart that needs no
  network or key (run in CI), the concepts with their ADRs, and the layer diagram.
- **Breaking: the package is layered** (`src/llm_ports/`, PyPA src layout). The 33 flat modules
  move into subpackages, bottom-up: `ports` (with `ports.outcomes`, was `failure`) <
  `observability` (`context`, `observation`, `NoopTracer`) | `grounding` (`numbers`, `slots`, the
  belt, `NumberLawGrounder`) | `prompts` (`packs`, `manifest`, `RepoPromptSource`) < `call`
  (`generate`, `call.roles`, `call.graders`, `call.schema`) < `evals` (`GauntletEvaluator`,
  `evals.judge`, `evals.refute`) | `rag` (`rag.chunking`, `rag.metrics`) | `provenance` (was
  `content`) < `adapters` (`pydantic_ai`, `pydantic_evals`, `langfuse`, `otel`, `http`,
  `lettucedetect`, `sqlglot`) | `testing` (`testing.langfuse`). `reference` is dissolved into
  the packages above. The root keeps its names. The map is `docs/REDESIGN.md` §1.
- Every module declares `__all__`, sorted (ruff `RUF022`); a test asserts each name resolves.
- import-linter contracts (`pyproject.toml`) hold the layers, keep adapters independent and keep
  vendor imports inside `adapters` and `testing`; `tests/contract/` runs them on every leg.
- Tests mirror the package; fixtures live in `tests/fixtures/`.
- **Breaking: every framework is an extra.** `pip install llm-ports` installs pydantic, jinja2 and
  pyyaml; pydantic-ai and httpx move to the `pydantic-ai` and `http` extras (`all` = every extra
  but `lettucedetect`). An adapter imported without its extra fails with the install line.
  `tests/contract/test_core_imports.py` and the `core-only` CI job hold the core vendor-free.
- **Breaking: the tier key `box` is renamed `self_hosted`** (`Tier.self_hosted`,
  `GenRequest.self_hosted`), default true. `GenRequest.label` defaults to `"chat"`.
- **Breaking: names moved to the layer that owns them.** `outcome_for_status` and `REQUEST_FAULT`
  -> `ports.outcomes`; `strict_json_schema` -> `adapters.pydantic_ai`; `EventHook` (and the new
  `log_events`) -> `observability`, so `call` no longer exports `EventHook` or `Observation`;
  `IndexOrderedTransport` / `INDEXED_LISTS` are imported from `adapters.http` (or
  `adapters.pydantic_ai`), the module `index_order` is private; the Protocols live in
  `ports._protocols`, still exported from `ports`.
- **Breaking: helpers that were never the contract are private:** `capture`, `record_response`,
  `Capture` (`CaptureLike` stays public), `call.trace_output`, the prompt source's
  `kind` / `wire` / `served`.
- **Breaking: `evals.judge.rubric` takes no domain vocabulary.** The number law's examples are the
  consumer's, passed as `examples=numbers.LawExamples(paraphrase=..., fact_names=...)`; with the
  0.12 examples the text is byte-identical to 0.12 (the golden test).
- `load_tiers` takes a mapping as well as a path; checks and errors name it `<mapping>`.
- `__version__` is read from the installed metadata.
- Logger names follow the modules (`llm_ports.adapters.langfuse.tracer`, `.prompt_source`,
  `llm_ports.call`).
- Long functions split on merit (`call.generate`, the pydantic-ai generator); magic numbers named
  (`CHAIN_LIMIT`, `DEFAULT_TIMEOUT_S`, `SYSTEM_CAP`, `SCHEMA_CAP`).
- `uv.lock` refreshed to the latest releases (pydantic-ai-slim and pydantic-evals 2.65.0).

### Deprecated

- The tier key `box`: a table that still sets it loads, with a `DeprecationWarning` pointing at
  the `load_tiers` caller; a tier setting both `box` and `self_hosted` is refused.

### Fixed

- The `pydantic-ai` extra names httpx: the adapter builds an httpx client, and from pydantic-ai
  2.6x / openai 3.4x neither depends on httpx (both moved to httpx2). The run's usage is read as
  the property pydantic-ai made it, so 2.65 no longer warns on `usage()`.

## [0.12.0] - 2026-11-03

No behaviour change and no public name change; the release carries documentation, tooling and
dependency floors.

### Added

- `numbers.law_text(mode, *, web)`: the number law's one English statement, beside the check it
  states (`numbers.loose`). `judge_sampling.rubric` composes it; its output is byte-identical to
  0.11.0 for every grounding mode and web flag, pinned by `tests/test_rubric_golden.py`.
- Architecture decision records `docs/adr/0001`–`0008` (MADR), holding the rationale and the
  measured evidence that used to live in docstrings.
- `CONTRIBUTING.md`: the docstring rules, where history goes, how to release.
- A `pre-commit` hook that rejects deployment vocabulary in `llm_ports/`, run in CI.
- CI: pytest on Python 3.12, 3.13, 3.14 and 3.15 (Ubuntu) and 3.13 (Windows); the suite at every
  dependency's declared lower bound (`--resolution lowest-direct`); a branch-coverage floor with
  Codecov upload over OIDC; `ruff format --check`; `twine check --strict` on the build; `zizmor`
  over the workflows; every workflow defaults to `permissions: {}`.

### Changed

- Every docstring states the contract in Google style, with invariants in an `Invariants:`
  section; ruff's `D` rules (Google convention) enforce the layout.
- The tree is formatted with `ruff format`.
- Dependency floors match what is tested: `pydantic>=2.12` (already required by
  `pydantic-ai-slim>=2.57`) and, for the `sql` extra, `sqlglot>=30.22`. Older sqlglot drops
  `LIMIT ALL` at parse time, so `sql_guard.guard` capped the query instead of refusing it.

### Fixed

- `content.print_gate` and `DataClass.allows` document the `ValueError` they raise for an audience
  outside `AUDIENCES`; the old text said `print_gate` never raised.

## [0.11.0] - 2026-11-03

### Added

- `ports.Reranker`, the tenth port, and `Reranked` (scores in input order, order-only; never
  raises for a model, wire or gate failure). Also exported from the package root.
- `reranker_http`: `HttpReranker` over the Cohere/Jina-shaped `/rerank` wire, `payload`,
  `scores_from`. Every document is scored exactly once (indices exactly `0..n-1`) and every score
  is finite, or the result is `invalid`.
- `observation`: `observe(tracer, ...)` opens one generation around a block and ends it once
  (`ERROR` and `latency_ms` on an exception); `PortObservation` (was `call._PortObservation`) with
  `usage_counts()` and `fail(exc, metadata)`; `opt_int`. A call that reported neither usage count
  stamps `tokens_unmeasured: true`. `call.tracer_trace` is built on `observe`.
- `langfuse_tracer` (extra `langfuse`): `LangfuseTracer(client, ..., on_event=)`,
  `LangfuseGeneration`, `usage_details`, `trace_id`.
- `langfuse_prompt_source`: `LangfusePromptSource(client, seed_for, ..., on_event=)`; the repo
  leads and the label mirrors. Duck-typed client, no SDK import.
- `otel_gen_ai` (extra `otel`): `gen_ai_span`, `record_gen_ai` (back-dated), `GenAiRecorder`;
  attribute names from `opentelemetry-semantic-conventions`, emitting `gen_ai.provider.name`
  beside the deprecated `gen_ai.system`.
- `sql_guard` (extra `sql`): `guard(sql, policy)`, `SqlGuardPolicy` (with `dialect`, default
  postgres), `SqlGuardError`, `FORBIDDEN_NODES`, `POSTGRES_DENY_FUNCTIONS`.
- `testing.StubReranker`; `testing_langfuse` (extra `langfuse`): `LangfuseRig`, `observed`,
  `FakeLangfusePrompts`, `RefusingLangfuse`.

### Changed

- `index_order.IndexOrderedTransport` moved out of `pydantic_ai_embedder` (still importable
  there, the same object) and also orders `/rerank` replies' `results`.

## [0.10.0] - 2026-11-03

### Added

- `pydantic_evals_judge` (extra `evals`): `PydanticEvalsJudge(role, model=|model_for=)`,
  `JUDGE_PROFILE`, `clean_reason`, `verdict_of`, `judge_inputs`.
- `judge_sampling`: `Seen`, `seen_for`, `schema_of`, `judge_input`, `reply_text`, `sample_key`,
  `selected`, `rubric(role, seen, *, platform, mode, today, tz_label)`, `verdict_label`.
- `lettucedetect_grounder` (extra `lettucedetect`): `LettuceDetectGrounder`, `load_detector`,
  `Detector`, `MODEL`, `MAX_CONTEXT_CHARS`, `WINDOW_REASON`.
- `grounder_http`: `HttpGrounder`, `GrounderUnavailable`, `payload`.
- `claim_refute`: `refute_slots`, `refute_prompt(pack, ...)`, `refute(generate, role, *, pack, ...)`,
  `RefuteClaim`, `GenerateFn`.
- `json_schema`: `research_schema`, `RESEARCH_ANALYSIS`, `ANALYSIS_KEY`, `without_analysis`,
  `research(generate, role, ...)`.
- `testing.StubDetector`.

## [0.9.0] - 2026-11-03

### Added

- `chunking`: `chunk_text`, `break_floor`, `max_chars_for_chunks`, `content_hash`,
  `should_ingest`, `CHUNK_CHARS`, `CHUNK_OVERLAP`.
- `retrieval_metrics`: `first_rank`, `hit_at_k`, `reciprocal_rank`, `agree_at_k`, `mean`, `clears`.
- `reference`: `GauntletEvaluator`, `NumberLawGrounder`, `RepoPromptSource`, `NoopTracer`,
  `NoopGeneration`.
- `pydantic_ai_replay`: `Recorder`, `replay`, `Recording`, `key`, `NotRecorded`.
- `testing.StubCiter`, `testing.StubPromptSource`; `ports.Seed` (also exported from the root).
- `call_graders.TEXT_ONLY_GRADERS`, `graders_for_inputs`.

### Changed

- `call.generate` drops `TEXT_ONLY_GRADERS` for a call with `images=` or the new `web=True`, so an
  image or a web tier no longer fails `numbers_from_inputs` by construction. With no `trace` hook
  the call observes into `tracer_trace(NoopTracer())`, the package's one null sink.

## [0.8.1] - 2026-11-03

### Fixed

- `IndexOrderedTransport` re-sorts an `/embeddings` reply's `data` by `index`. pydantic-ai drops
  `index`, so a server answering out of order put every vector on its neighbour's row, which the
  count check cannot see. `openai_compatible_embeddings` always wraps its transport with it.

## [0.8.0] - 2026-11-03

### Added

- `ports.Embedder`, the ninth port, and `Embedded(vectors, outcome, stamp, reason, input_tokens)`:
  one vector per text in one named space; `input_tokens=None` when the wire reported no usage.
- `pydantic_ai_embedder.PydanticAIEmbedder` on pydantic-ai's `OpenAIEmbeddingModel`: count and
  dimension checks (a short batch or a wrong dimension is `invalid`, never a partial result),
  batching, an asymmetric query prefix, and the generator's never-raise outcome classification.
- `openai_compatible_embeddings(base_url, model_name, key, transport=)`.
- `testing.StubEmbedder`: deterministic hashed unit vectors.

## [0.7.0] - 2026-11-03

### Added

- `content`: `ContentItem` (`prov:Entity`), `Activity` (`prov:Activity`), `DataClass` (rights
  `public < owned < licensed < scraped`, `private`, `link_required`; `join` takes the most
  restrictive), `CEILING` per audience, and `print_gate(item, audience) -> GateVerdict`: ok, or one
  named refusal (`rights`, `unclaimed`, `uncited`, `unsourced`, `link`).

## [0.6.0] - 2026-10-31

### Added

- `slots.to_prose(text)`: context a digit-free grammar can read with no figure to reach for. Every
  digit run is removed whole (`numbers.DIGITS`), every character outside `PROSE_CHARS` becomes a
  space.

### Fixed

- `__version__` matches the package version (it said 0.3.0).

## [0.5.0] - 2026-10-31

### Added

- `call_graders.nullable_paths(model)`: the nullable leaf paths of a pydantic model.

### Changed

- `call_graders.schema_complete` reads a None on a nullable pydantic field as an answer; a None on
  a required field still fails, and a dict value is graded as before.

## [0.4.0] - 2026-10-29

### Added

- `numbers.loose(text, allowed, words_ok)`: the number law in one function. Digit runs by value
  not in `allowed`, then spelled numbers and number-word tails not in `words_ok`, in order and
  named.
- `grounding.loose`, `slots.loose`; `grounding.belt` and `slots.belt` count `loose`.

### Changed

- `numbers.uncited` is `loose` sorted into the cited-spans shape (same results on every pinned case).
- `call_graders.numbers_from_inputs` scores the distinct figures of `loose`, so spelled numbers
  count; the prompt's own words and a `%` license them.

## [0.3.0] - 2026-10-28

### Added

- `slots`: grounded prose by construction. `PROSE_CHARS`, `prose_pattern`, `slot_pattern` (the
  digit-free grammar), `SLOT`, `ID`, `cited`, `fill`, `problems` (unknown slot, stray brace, cited
  twice), `belt` over filled text.
- `numbers.canon` and `numbers.digits`: digit runs compare by value ("2.20" == "2.2").

### Changed

- `grounding.belt` compares digit runs by value.

## [0.2.0] - 2026-10-23

### Added

- `grounding`: `Problem(path, reason, detail="")`, `describe`, `retry_message`,
  `belt(text, allowed, words_ok, *, strip_links)`, `allowed_numbers(texts)`.
- `failure_reason(exc, *, with_cause=False)`: an optional ` <- <cause reason>` tail, cut by the
  same body-safe rule and within `REASON_MAX`.

## [0.1.1] - 2026-10-22

### Added

- `py.typed` (PEP 561).
- A release workflow: a `v*` tag builds the wheel and sdist from the tagged commit, refuses a
  tag that does not match the package version, and attaches both to a GitHub release.

## [0.1.0] - 2026-10-22

### Added

- The ports (Protocols and frozen value types), roles over a consumer's tier table, prompt packs
  named by content sha, per-call graders, `generate()` with named outcomes and `Hooks`, the
  pydantic-ai `Generator` adapter, and test doubles.

[Unreleased]: https://github.com/mjdevaccount/llm-ports/compare/v1.8.0...HEAD
[1.8.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.7.0...v1.8.0
[1.7.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/mjdevaccount/llm-ports/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/mjdevaccount/llm-ports/compare/v1.0.0rc1...v1.0.0
[1.0.0rc1]: https://github.com/mjdevaccount/llm-ports/compare/v0.12.0...v1.0.0rc1
[0.12.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/mjdevaccount/llm-ports/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mjdevaccount/llm-ports/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/mjdevaccount/llm-ports/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mjdevaccount/llm-ports/releases/tag/v0.1.0
