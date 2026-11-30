# Functional assessment, November 2026

Status: ASSESSMENT, 2026-11-29, of `main` at `ad1b9e7` (1.37.0). No code changed. This file is the
record of one full read of the library, so the read does not have to be repeated: what works, what
is wrong, what is missing, and the order to do it in.

## How to read this

Every finding carries one of three marks:

- **CONFIRMED**: the code path was read end to end, and where a probe is named the behaviour was
  run and observed (the probe outputs are in the appendix).
- **PLAUSIBLE**: the code reads that way, but the path was not exercised, or it depends on an
  adapter honouring something.
- **UNVERIFIED**: stated by a design note or inferred; not checked against code.

A finding is one of two kinds. A **defect** is behaviour that contradicts what the library itself
says (a docstring, an ADR, the README). A **gap** is something a consumer building on the library
has to write for itself today.

Scope: every module under `src/llm_ports/` except the frozen copies of `learn` and `forecast`
(moved to groundwork; only their inbound imports were checked). The core (`ports`, `call`,
`grounding`, `rag`, `provenance`, `prompts`, `evals` claim path) was read directly. The adapters,
`observability`, `market` and the `testing` kit were read by two delegated reviewers; section 6
marks which of their findings were re-checked here and which stand on the reviewer's reading.

Baseline on 2026-11-29 at `ad1b9e7`, Windows, Python from the locked environment:
`uv run pytest -q --cov` gave 2434 passed, 21 skipped, total coverage 98.41% against a floor of
98.0%. Every defect below therefore sits in code the suite passes over: each fix needs a test that
fails first.

## Verdict

The foundation is sound and unusually disciplined. Named outcomes hold across the call path, the
layering is enforced by tests rather than by convention, the number law is one implementation that
every reader shares, and the claim-by-claim judge is a better design than a whole-reply rubric for
a small model. Nothing found here calls for a redesign.

The weakness is at the joins. The library has strong parts for grounding (slots, the number law,
the derivation re-check, the claim judge, the print gate) and each is tested alone, but no code
path runs them together, and three of them disagree about what a "fact" is. The same is true of
retrieval: the value types for a cited answer exist and are well shaped, but nothing in the
library produces one. And the tool-using conversation path, which is where an ungrounded figure is
most likely, is the path with the least grounding applied to it.

For a consumer running a small self-hosted model, the order of value is therefore:

1. Fix the handful of places where a check passes something it should not (section 2).
2. Build the one pipeline that links the grounding parts (section 4), with citations as its first
   user (section 3).
3. Widen the typed control surface over the model (section 5).

## 1. Ranked work list

Highest value first. "Size" is S (a day or less), M (several days), L (a week or more).

| # | Item | Kind | Size | Section |
|---|---|---|---|---|
| 1 | The claim judge accepts `supported` with no evidence | defect | S | 2.1 |
| 2 | `numbers_from_inputs` does not read the system text | defect | S | 2.2 |
| 3 | The conversation path grades against the last user message only | defect | M | 2.3 |
| 4 | A cited-answer generator (`Citer`) with an id-enum grammar | gap | M | 3 |
| 5 | One grounded-generation pipeline linking slots, citer, grounder, gate | gap | L | 4 |
| 6 | One fact table shared by slots, derive and the claim judge | defect | M | 2.6 |
| 7 | Typed control surface for a self-hosted model | gap | M | 5 |
| 8 | Prompt templates render in an unsandboxed Jinja environment | defect | S | 2.7 |
| 9 | The belt misses number words outside its list | defect | S | 2.4 |
| 10 | Consumer hooks can lose an `ok` reply | defect | S | 2.8 |
| 11 | A `Retriever` implementation, fusion and a context packer | gap | L | 3 |
| 12 | The conversation path has no facade deadline cutoff | defect | S | 2.9 |
| 13 | The claim judge asks one claim at a time, serially | gap | S | 2.11 |
| 14 | The print gate checks citation structure, not support | gap | M | 2.12 |
| 15 | Number-law format limits (locale, sign, leading point) | defect | S | 2.5 |
| 16 | Live `evals` imports the frozen `learn` copy | defect | S | 2.13 |
| 17 | Coarse two-step trimming | defect | S | 2.10 |

This table ranks the core findings only. Section 6 adds the adapter, observability, SQL guard and
testing-kit findings, and section 6.6 gives the merged order of the first ten pieces of work. The
plan in section 8 follows the merged order.

## 2. Core findings

### 2.1 The claim judge accepts `supported` with no evidence (CONFIRMED, probe 7)

`evals.claim_judge.read_verdict` holds a verdict to its evidence in one direction only. A quote
that is not in the facts abstains, and `contradicted` with no quote abstains
(`src/llm_ports/evals/claim_judge.py:181-188`). But a `supported` or `derived` label with an empty
quote and no fact ids is returned as `judged` (`claim_judge.py:189`).

Consequence: a judge that answers `supported` to every claim, citing nothing, passes every case.
A small model under load does exactly this. The asymmetry is deliberate ("code never rules a claim
ungrounded"), and it is right that code never *fails* a claim, but an unevidenced `supported`
should abstain, not pass: `aggregate` already turns a case whose material claims all abstained
into `unjudgeable` (`claim_judge.py:285`), which is the honest reading.

Fixed by ADR-0035: on a `grounding` question, a `supported` or `derived` verdict with neither a
quote nor a fact id abstains. A `contradiction` question's `consistent` asserts an absence, which
no fact shows, so it still needs no evidence. Measure the change on the gold set before and after
(`claims.agreement`): the abstention rate will rise, and that rise is the size of the problem.

### 2.2 `numbers_from_inputs` does not read the system text (CONFIRMED, probe 5)

The number law as stated to a model judge says a figure is licensed when it appears in "its
prompt, its system instructions or an attached image" (`src/llm_ports/grounding/numbers.py:423-426`).
The deterministic grader is handed the user prompt only: `call.generate` passes `prompt` to
`score_all` (`src/llm_ports/call/_generate.py:245`), and the grader builds its allowed set from
that one string (`src/llm_ports/call/graders.py:281`).

Consequence: a figure the consumer placed in the system text is scored as invented, and when the
role gates on the grader the reply is re-asked and then refused. The grader and the judge disagree
about the law, which ADR-0003 exists to prevent.

Fix: the grader input should be the call's whole text input. The smallest change keeps the
`CallGrader` signature and passes `system + "\n" + prompt` as the first argument at the two call
sites (`_generate.py:245`, `call/_gate.py:104`); `echo` reads the same argument and is unaffected
in meaning.

### 2.3 The conversation path grades against the last user message only (CONFIRMED by reading)

`call.stream` takes `prompt = _last_user(pre.messages)` (`src/llm_ports/call/_chat.py:263`) and
hands it to the same grading step (`_chat.py:290`). Tool results, earlier turns and the system
text are not in it. `graders_for_inputs`, which drops the text-only graders for an image call in
`generate` (`_generate.py:475`), is not applied here at all.

Consequence: on a tool-using turn, every figure the model correctly reports from a tool result is
scored as invented by `numbers_from_inputs`. Gates do not apply to a conversation (ADR-0028,
`_chat.py:26`), so nothing is refused, but the score is wrong in the direction that trains a
reader to ignore it. The conversation path therefore has no usable grounding signal today, and
it is the path where a model reads the most unvetted text.

Fix, in two steps. First, build the grader input from the whole turn: system text, every message
text and every tool result of this call (`Generated.messages` carries the new ones). Second,
decide what a gate means for a conversation: a final-answer gate (grade the last assistant text
against the turn's tool results, re-ask once) is well defined even though a mid-stream gate is
not. That second step is a design decision and wants an ADR.

### 2.4 The belt misses number words outside its list (CONFIRMED, probe 1)

`NUMBER_WORDS` starts at "two" and holds cardinals, scale words and the cut-off tails
(`src/llm_ports/grounding/numbers.py:33-40`). It does not hold "one", "zero", "half", "dozen",
"twice", "double", "triple", "quarter" or any ordinal. `slots.belt("We sold one item, a dozen
more, half of them twice.", {})` returns 0.

Consequence: under a digit-free grammar the model can still state a count the inputs never
rendered, and the belt, which the README and `slots` describe as zero by construction, does not
see it. "One" is left out for a good reason in free prose (it is a pronoun as often as a number),
so the fix is not simply a longer list.

Fix: a second, wider word list used only where the grammar is digit-free (`slots.loose`), where a
false alarm costs a re-ask and a miss costs an invented count. Keep the narrow list for free
prose. Soften the README sentence "cannot write a number at all" to what the code guarantees.

### 2.5 Number-law format limits (CONFIRMED, probes 2 to 4)

- `canon` drops every comma as a thousands separator (`numbers.py:136`), so an input "1,5"
  (a decimal comma) licenses "15" in the reply.
- `NUM` needs a leading digit (`numbers.py:27`), so ".5" reads as 5.
- A sign is not part of a run: "-5%" is licensed by "+5%".

None of these is a regression, and the first two fail in the unsafe direction only on inputs
written in a format the library does not claim to read. They should be stated as limits in
ADR-0003 and in the `numbers` docstring, and the comma rule should take a locale switch before a
consumer feeds it non-US text. The sign case belongs to the claim judge, not the number law, and
the guide should say so.

### 2.6 Three fact tables that do not agree (CONFIRMED, probe 6)

- `slots` keys facts by an id matching `[a-z_:]+` and holds each value as rendered text
  (`src/llm_ports/grounding/slots.py:40`).
- `derive.recheck` reads fact ids as Python names and values as numbers. An id holding a colon is
  cut at the colon as a comment (`src/llm_ports/grounding/derive.py:254`), and a value that is a
  string is dropped (`derive.py:193`). Both end in `unchecked`, so nothing passes wrongly, but a
  slot-style fact table cannot be re-checked at all.
- `evals.claims.Fact` is `(id, text)`, numbered `F1`, `F2` from Input lines
  (`src/llm_ports/evals/decompose.py:138`).

Consequence: a consumer that renders facts for slots, wants a derived figure re-checked, and wants
the judge to cite the same facts, builds three tables by hand and keeps them aligned by hand.

Fix: one `Fact` value type in `grounding` (id, numeric value when it has one, rendered text,
source chunk id when it has one) with three projections: the slot map, the names `derive` reads,
and the judge's fact table. This is the keystone of section 4.

### 2.7 Prompt templates render in an unsandboxed Jinja environment (CONFIRMED unsandboxed, probe 8; exploit path PLAUSIBLE)

`prompts._packs._env` builds a plain `jinja2.Environment` (`src/llm_ports/prompts/_packs.py:67`).
A template string can reach Python internals through attribute access; the probe counted the
subclasses of `object` from a one-line template. For a pack on disk that is acceptable: the file
is reviewed code. But `Pack.render_source` renders *candidate* text that is not the installed
source (`_packs.py:147`), and the golden runner calls it with a candidate
(`src/llm_ports/evals/golden.py:87`). The prompt-tuning adapter evolves template text with a
model (`src/llm_ports/adapters/gepa.py`), so a model-written template can reach `render_source`.

Fix: build the environment as `jinja2.sandbox.ImmutableSandboxedEnvironment`. Rendering of an
ordinary template is byte-equal, so the content-sha and identity pins do not move; the existing
pin tests prove it.

### 2.8 Consumer hooks can lose an `ok` reply (CONFIRMED by reading)

`Hooks.admit`, `Hooks.on_scores` and `Hooks.on_ok` are called with no guard
(`src/llm_ports/call/_generate.py:315`, `:436`, `:438`). An exception in a sampler hook after a
successful, paid-for call propagates out of `generate` and the reply is gone. `run_tool` guards
its own hook and logs (`src/llm_ports/call/tools.py:125-128`), so the library already holds the
other position for telemetry.

Fix: `on_scores` and `on_ok` are telemetry and should be guarded the way `on_call` is, with an
`llm_hook_failed` event. `admit` is policy: an admit hook that raises should refuse (`gated`),
not crash and not admit.

### 2.9 The conversation path has no facade deadline cutoff (PLAUSIBLE)

`generate` cuts off a `Generator` that ignores its deadline after `DEADLINE_GRACE_S`
(`_generate.py:487`). `stream` applies `asyncio.timeout_at` to the pre-flight count only
(`_chat.py:253`); the event loop over `chat.stream` is unbounded at the facade. Whether a call can
run past its deadline depends on each `Chat` adapter. The reviewers' notes on the two adapters are
in section 6.

Fix: bound the event loop the same way, ending the stream with `Finished(timeout, phase="total")`.

### 2.10 Coarse two-step trimming (CONFIRMED by reading)

`context.trim` stops once the characters removed reach the tokens over
(`src/llm_ports/call/context.py:199-205`). A token is several characters, so the first pass
usually removes too little; the pre-flight then calls `trim` again with no target, which drops
every turn the policy allows (`src/llm_ports/call/_preflight.py:143-151`). The result fits, but
it jumps from "not enough" to "everything", discarding history that would have fitted.

Fix: iterate, dropping the oldest turn and recounting, up to a small bound on count requests; or
scale the character target by the measured characters-per-token of this very history, which the
first count already gives exactly.

### 2.11 The claim judge is serial (CONFIRMED by reading)

`grade` awaits one `judge_claim` at a time (`claim_judge.py:368-372`), up to 24 per case. On a
server with one slot that is the right behaviour, and `claim_slots` is laid out so a prompt cache
reuses the shared prefix. On a server with several slots it leaves most of them idle. A
`concurrency` argument (default 1) over a bounded gather is a small change; the `Limiter` port
already bounds the wire.

### 2.12 The print gate checks citation structure, not support (CONFIRMED by reading)

`print_gate` refuses an item whose claims cite nothing, cite an unknown id, or cite a chunk with
no source, date or owed link (`src/llm_ports/provenance/_content.py:239-251`). It never asks
whether the cited chunk supports the claim, and `ContentItem.verdict` is carried but not read.
That is consistent with its docstring ("reads nothing but the item"), so this is a gap, not a
defect: an item can pass the gate with every claim citing a real chunk that says something else.

Fix: carry each claim's `GroundingVerdict` on the item (a `supported` flag in `Claim.meta` is
enough) and add one refusal, `unsupported`, after `uncited`. The gate stays pure.

### 2.13 Live `evals` imports the frozen `learn` copy (CONFIRMED by reading)

`src/llm_ports/evals/claims.py:35` imports `Agreement` from `llm_ports.learn.examples`. The
`learn` package is a frozen copy held equal to its new home by a parity test; while a live module
imports it, the copy cannot be removed.

### 2.14 Smaller notes

- The pre-flight for `generate` counts the prompt text only; images are not counted
  (`_preflight.py:196`). An image-heavy call can pass the check and overflow on the wire, which
  `llm_count_optimistic` then reports.
- A tier that fails over records its attempt with a latency of 0.0 (`call/_fallback.py:97`).
- Gate graders run twice per accepted reply: once in the validator, once in `_grade`
  (`_gate.py:104`, `_generate.py:245`). Cost only; a pure grader gives the same answer.

## 3. Retrieval and citations

The question asked: when the library retrieves, does it offer ways to handle citations?

**What exists.** The value types are right and already hold the important rule, that a citation
is a chunk id and never a URL the model typed:

- `Chunk` carries id, text, title, source, url, `as_of`, an order-only score and a free `meta`
  (`src/llm_ports/ports/_types.py:36-60`).
- `Claim` carries text and `evidence_ids`; `CitedAnswer` carries claims and the chunk universe,
  and `unknown_ids()` names any citation that resolves to nothing (`_types.py:64-103`).
- The `Citer` port states the contract (`ports/_protocols.py:94-107`) and has a conformance check.
- The `Grounder` port checks one claim against the spans it cites; `NumberLawGrounder` applies
  the number law (`grounding/_grounder.py`), and an entailment detector sits behind the same port.
- `print_gate` refuses an uncited, unsourced or link-owing item (`provenance/_content.py:226`).
- Two graders read citations: `citations_resolve` (`evals/golden.py:210`) and `cites_url`
  (`call/graders.py:314`).
- `rag.chunking` splits text and detects change; `rag.metrics` scores a ranking.
- `Embedder` and `Reranker` are full ports with adapters.

**What is missing.** Nothing in the library produces a `CitedAnswer`, and nothing retrieves:

- **No `Citer` implementation.** The only one is `StubCiter`, which asserts nothing
  (`src/llm_ports/testing/_stubs.py:231-239`). A consumer writes the prompt, the schema, the
  parser and the unknown-id handling itself.
- **No `Retriever` implementation**, no vector or keyword search adapter, no rank fusion.
- **No citation grammar helper.** The library already knows the right technique and uses it for
  the judge: `verdict_schema` makes the cited fact ids an enum of the ids shown
  (`evals/claim_judge.py:142`), so the grammar cannot emit an id that does not exist. The same
  move for chunk ids is not offered.
- **No span-level citation.** `chunk_text` returns `list[str]` with no offsets and no ids
  (`rag/chunking.py:50`), so a claim can cite a chunk but not the sentence inside it, and a quote
  cannot be located in its source document.
- **No quote verification** for answers, though `decompose.occurs` and `read_verdict`'s
  quote-in-evidence check are exactly the needed primitives.
- **No citation rendering**: nothing turns `evidence_ids` into numbered markers, footnotes or
  links, and nothing checks a rendered answer's markers against its claims.
- **No context packer**: choosing which chunks fit the window, in which order, with which header,
  is left to the consumer, although `Budget` and `TokenCounter` exist.
- **Metrics are any-of only**: hit at k and reciprocal rank of the first relevant id. No recall
  at k, no nDCG, no per-claim citation precision or recall.
- **No abstention shape**: a `Citer` has no way to say "the chunks do not answer this" other than
  returning no claims.

**What to build, in order.**

1. `rag.cite`: `citation_schema(chunk_ids, ...)` (claims, each with `evidence_ids` as an enum of
   the ids given, `minItems` 1, and a prose pattern from `slots` when figures must be cited by
   slot), and `GenerateCiter`, a `Citer` over the consumer's own `generate`, built the way
   `GenerateClaimJudge` is. Unknown or missing citations become validator problems, so the
   existing re-ask and gate machinery handles them.
2. Chunk identity and offsets: `chunk_text` gains a sibling that returns `Chunk` values with a
   stable id (document id plus content hash) and start and end offsets in `meta`.
3. `rag.cite.verify`: each claim through a `Grounder` chain (number law, then entailment), the
   verdict written on the claim, unsupported claims pruned or the answer refused.
4. `rag.cite.render`: markers, a reference list, and the inverse check.
5. `rag.pack_context`: chunks into a token budget, with the header and the id each chunk is cited
   by.
6. `rag.fuse` (reciprocal rank fusion is pure and small) and a reference `Retriever` that
   composes an `Embedder`, a store callable and a `Reranker`. A store adapter is a new extra.
7. Metrics: recall at k, nDCG, citation precision and recall per claim.

Items 1, 3 and 4 need no new dependency and no new port.

## 4. The missing link: one grounded-generation path

The consumer's stated need is control and grounding for a self-hosted model, with the mechanics
linked together. The parts exist; the link does not. Today a consumer wires this by hand:

1. render facts once (`slots`), redact free text (`slots.to_prose`, `numbers.redact`);
2. build a grammar that admits only slot ids (`slots.slot_pattern`) and, for retrieval, only chunk
   ids (missing, section 3);
3. call `generate` with a validator built from `slots.problems`;
4. fill the slots, run the belt;
5. re-check any derived figure (`derive.recheck`);
6. judge what code could not settle (`claim_judge.grade`);
7. assemble a `ContentItem` and ask `print_gate`.

Each step has its own input shape (section 2.6), and steps 4 to 7 are not on the call path at
all: `call.generate` knows graders and gates, but not slots, not derivation, not claims.

**Proposal: `call.grounded`** (a module in `call`, above `grounding`, below `evals`; the judge
step is passed in as a callable so the layer order holds). One function takes a role, a fact
table, optional chunks and an output shape, and returns a result that carries the filled text,
the claims with their evidence and verdicts, the belt count, the derivation re-checks, and one
named outcome. Its stages are the seven above, each already implemented, each reported on the
result's stamp so a trace shows which stage refused. A stage that is not configured is skipped
and says so, the way a dropped gate does today (`stamp["gates_dropped"]`).

This is the highest-leverage build in the list because it turns six separately correct mechanisms
into one that a consumer cannot wire wrongly, and because every other grounding improvement
(sections 2.1 to 2.6, section 3) lands inside it. It needs the shared fact table (2.6) first.

## 5. Control over a self-hosted model

The typed surface today is: temperature, a token ceiling, a thinking switch, strict JSON Schema
output, tool choice and tool parallelism, the deadline, retry and limiter, and a prompt-cache
hint. Everything else is untyped pass-through, and section 6.1 shows the pass-through is narrower
than the port says (W1).

What reaches the wire, from the wire-layer review (observed on a mock transport unless marked):

| Control | Status |
|---|---|
| temperature, max tokens | Typed on `Role`. The ceiling is sent as `max_completion_tokens` (W14). |
| top-p, seed, logit bias | Pass-through under keys the vendor layer knows. |
| top-k | Dropped with an `unsupported` warning; reachable only inside `extra_body`. |
| min-p, repeat penalty, other samplers | Dropped silently at top level (W1); `extra_body` only. |
| stop sequences | Pass-through as `stop_sequences`; the key `stop` is dropped silently. |
| log probabilities | The request can ask for them; the reply's values are never surfaced. |
| JSON Schema output | Always strict for a non-`str` output. No choice of JSON-object, tool-call or prompted mode (W16). |
| raw grammar, regex-guided output | `extra_body` only, and only with `output=str`. |
| thinking | A boolean. No budget or effort. Reasoning text is kept on the chat path and discarded on the one-shot path. |
| tool choice | `none` is sent; `required` is not sent (warned); a tool name does not force (W15). |
| prompt cache | `cache_prompt` through `Role.cache_prefix`. No slot pinning. |
| context window | A static table value. No discovery from the server. |
| token counting | One gateway's counter route only. A bare self-hosted server's own tokenize route is not spoken, so the pre-flight is `unknown` there (by reading). |
| health | Lists models. Does not check the configured model is among them, and cannot tell loading from down (by reading). |
| embeddings | Batch of 16, sequential. A query prefix is hard-wired; no document prefix, no dimension request. A table-built embedder gets none of the options (by reading). |
| reranking | One request shape and one reply shape; no top-n. A redirect or an unexpected path fails (W11, W12). |
| record and replay | Non-streamed text replies only (W9). |

What the core exposes, read directly:

- A role sets `max_tokens`, `temperature`, a `thinking` switch and a free `settings` mapping
  (`src/llm_ports/call/roles.py:481-487`); `GenRequest.settings` is "sent to the model verbatim"
  (`ports/_types.py:212`). Everything else a local server accepts (top-k, min-p, repeat penalty,
  a raw grammar, log probabilities, a slot id) travels in the untyped `extra_body` inside that
  mapping, unchecked and unrecorded.
- The model table states capabilities in a closed vocabulary: `tools`, `json_schema`,
  `json_object`, `vision`, `thinking`, `cache`, `web`, `stream`, `count_tokens`, `embed`, `rerank`
  (`call/models.py:42-54`). There is no capability word for a raw grammar, for log probabilities
  or for a regex-constrained string, so a role cannot require them and a table cannot refuse a
  model that lacks them.
- Constrained output is JSON Schema only (`ports.json_output`, a pydantic model, or `str`). The
  slot grammar is expressed as a `pattern` inside a schema and relies on the server's
  schema-to-grammar converter (`grounding/slots.py:10-18` lists that converter's limits).
- A self-hosted model with `cache` gets `cache_prompt` (`call/context.py:235-237`).
- Thinking is a boolean. No budget, and no typed place for the reasoning text on a `Generator`
  result (`Part.kind == "reasoning"` exists for `Chat` only).

Gaps, in order of value for grounding a small model:

1. **Log probabilities.** No port type carries them. They are the cheapest confidence signal a
   local server gives: a classify field's top-two margin, or a per-token floor over a cited id,
   tells a caller when to abstain or escalate to a fallback tier. Add `logprobs` to the capability
   vocabulary and an optional field on `Generated`.
2. **Typed sampling.** A `Sampling` value (temperature, top-p, top-k, min-p, repeat penalty, seed,
   stop) on `Role`, translated per provider kind, recorded on the result's stamp, with a
   `CallWarning` when a provider drops one. Reproducibility of an eval run depends on these being
   recorded, and today they are not.
3. **Direct grammar.** A `GrammarOutput` beside `JsonOutput` for a raw GBNF or a regex, with a
   capability word, so the slot grammar can be sent as written instead of through a converter
   whose limits the library has to document.
4. **Self-consistency.** Nothing runs a role n times with n seeds and returns the agreement. For a
   small model this is the standard cheap check, and `request_for` already takes a per-call seed.
5. **Reasoning budget and reasoning text** on the one-shot path.
6. **Streaming for structured output**, so a long grammar-bound reply can be cancelled early when
   a prefix already fails a gate.
7. **Server discovery**: the context window, the loaded model and the tokenizer read from the
   server itself, so the pre-flight count works against a bare self-hosted server and a wrong
   table value is caught at start.
8. **Replay of streamed and tool-using calls** (W9), without which a conversation cannot be
   tested offline at all.

## 6. Adapters, observability and the testing kit

Read by two delegated reviewers on 2026-11-29; every row marked "probed" was run by the reviewer.
Rows marked † were then re-checked here, by reading the cited lines or by re-running the probe.
The rest stand on the reviewer's reading and should be reproduced by a failing test before a fix.
Ids are local to this section: W wire, O observability, S SQL guard, T testing kit, L experiment
and label adapters, X other.

### 6.1 Wire adapters (model, chat, embed, rerank)

| Id | Where | What happens | Mark |
|---|---|---|---|
| W1 † | `adapters/pydantic_ai/_result.py:189-204`; contract at `ports/_types.py:212` | A top-level setting the vendor layer does not know (`min_p`, `repeat_penalty`, `stop`, `typical_p`) is dropped with no `CallWarning`. Only keys the vendor layer itself declares unsupported warn. The port says settings are "sent to the model verbatim". Only `extra_body` keys and `stop_sequences` reach the wire. | CONFIRMED, probed |
| W2 † | `adapters/pydantic_ai/_core.py:320` against `_client.py:38,81` | The per-call `timeout` is one float (`attempt_s or total_s`), which replaces the client's separate 5 s connect bound. A host that accepts no connection spends the whole attempt before `timeout`, leaving nothing for retry or fallback. | CONFIRMED, probed |
| W3 † | `adapters/pydantic_ai/_capture.py:211-212` | A 2xx event-stream reply returns from the capture hook before its headers are recorded. Every streamed chat and every internally streamed generation loses gateway cost and the answering deployment, though headers need no body read. | CONFIRMED, probed |
| W4 | `adapters/pydantic_ai/_core.py:196,205`, `_result.py:67` | On a streamed chat, each assistant turn already in the history counts as a measured request with zero tokens: one real request with two prior turns reports `requests == 3`. A reply with no usage block then reads as 0 tokens, not unmeasured. | CONFIRMED, probed |
| W5 | `adapters/pydantic_ai/_chat.py:409-410` | A history with two adjacent non-assistant messages is merged by the vendor layer, the slice by history length skips the new turn, and the result is `ok` with `messages == ()`. Feeding a result's own messages back can produce that history. | CONFIRMED, probed |
| W6 | `adapters/_retry.py:178`, `adapters/pydantic_ai/_chat.py:271-304` | A consumer `on_event` hook that raises makes `generate` raise, and makes a chat stream hang forever: the producer dies before `Finished` is queued. | CONFIRMED, probed |
| W7 | `adapters/pydantic_ai/_generator.py:234-236`, `_chat.py:292-316` | A total deadline that expires after a reply arrived rebuilds the result without the capture: usage and cost are None although requests were sent and paid for. | CONFIRMED, probed |
| W8 | `call/models.py:164,226` against `adapters/pydantic_ai/_factory.py:192-243` | A provider table's `gateway` key is parsed and never read. Table-built generators get no gateway cost reader and no gateway classifier, so a budget refusal is retried as a rate limit. | CONFIRMED by reading |
| W9 | `adapters/pydantic_ai/replay.py:200-216,285-298` | Record and replay cover non-streamed requests only. A streamed call, the chat default, records nothing and replays as `internal`. Tool calls, reasoning and usage are not recorded at all. | CONFIRMED, probed |
| W10 | `adapters/pydantic_ai/_chat.py:445-447` | A streamed reply that arrived whole and then failed validation is reported `in_stream` / `interrupted`. | CONFIRMED, probed |
| W11 | `adapters/http/reranker.py:185-187`, `:178`; `adapters/_token_count.py:127` | A 3xx reply raises `AssertionError`; a malformed URL raises the client's `InvalidURL`. Both ports say never raises. | CONFIRMED, probed |
| W12 | `adapters/_index_order.py:33,41` | A rerank URL not ending exactly in `/rerank` is not re-sorted, and a score-ordered reply is then refused as out of order. | CONFIRMED, probed |
| W13 | `adapters/pydantic_ai/_generator.py:254-255,289` | With a fixed model, an output type that cannot be schematised raises out of `generate`; the table-built path classifies the same error as `internal`. | CONFIRMED, probed |
| W14 | `adapters/pydantic_ai/_factory.py:199` | `max_tokens` goes out as `max_completion_tokens`. A server reading only `max_tokens` runs with no ceiling. Server behaviour not tested. | PLAUSIBLE |
| W15 | `adapters/pydantic_ai/_chat.py:384-385` | `tool_choice` naming one tool among several sends an allowed-tools shape in `auto` mode: it does not force the tool, and a self-hosted server may not accept the shape. | PLAUSIBLE |
| W16 | `call/models.py:333-334` against `adapters/pydantic_ai/_core.py:288` | A model stating only `json_object` passes the capability check, but the adapter always sends a strict schema. | PLAUSIBLE |
| W17 | `adapters/claude_agent_sdk/_chat.py:230-232,299-303` | Tool runs are matched to results by name in completion order; two parallel calls to one tool can swap outputs. | PLAUSIBLE |

Read and found clean: the retry policy (`adapters/_retry.py`: one decision per attempt, cancellation
never retried, caps hold, a backoff past the deadline expires without sleeping), both classifiers,
the per-attempt timeout handling, the health probe, the gateway reader, the price reader, the
entailment detector and the tool-server adapter.

### 6.2 Observability

| Id | Where | What happens | Mark |
|---|---|---|---|
| O1 † | `observability/_observation.py:250` | `observe` calls the tracer's `start_generation` with no guard. A consumer-written `Tracer` that raises makes `generate` raise. `record` and the tee guard the same call. | CONFIRMED, probed |
| O2 † | `observability/_observation.py:128-131` | `score` is unguarded: a generation whose `score` raises, or a non-numeric value, escapes `generate` on a graded role. | CONFIRMED, probed |
| O3 | `observability/_tee.py:75-90`; `adapters/langfuse/tracer.py:176-186` | A raising `on_event` hook escapes at start, and at end it aborts the sink loop so later sinks never see `end`. | CONFIRMED, probed |
| O4 † | `adapters/_otel_tracer.py:165-176` | `span.end()` is the last statement of one suppressed block, after attributes and metrics, and the ended flag is set first. Any earlier failure leaves the span open for good. | CONFIRMED, probed |
| O5 | `observability/_observation.py:313-337`, `adapters/_otel_tracer.py:145,209` | `record` of an already-finished call writes a span and a duration metric of well under a millisecond instead of the call's real duration. | CONFIRMED, probed |
| O6 | `adapters/langfuse/tracer.py:93-130` | `end` drops finish, who answered and failure, assuming they are in metadata. True for `generate`, false for `record`. | CONFIRMED by reading |
| O7 | `observability/_context.py:33-40`, `call/_chat.py:237` | The feature tag is a context variable set around generator yields. A stream abandoned midway leaves it set in the consumer's task, and later calls are mis-tagged. | CONFIRMED, probed |

Gaps: the only metrics are one duration histogram and five token counters; there is no counter for
cost, outcome, retry, fallback, limiter wait or gate refusal. No durable per-call sink ships (no
file or database tracer), so a consumer that wants a call ledger writes a `Tracer`, and O1 and O2
are what break when that tracer has a bug. The span is not made current, so nested calls are not
children. Scores are dropped on the span path. No tracer call carries a session id.

### 6.3 SQL guard

Probed with one allowed schema, the shipped deny list and `max_rows=200`.

| Id | Where | What happens | Mark |
|---|---|---|---|
| S1 † | `adapters/sqlglot.py:143-150` | CTE names are collected over the whole tree and exempt any unqualified table of that name, ignoring scope. `WITH x AS (SELECT * FROM x) SELECT * FROM x` passes for any `x` on the search path: the schema allowlist is bypassed. | CONFIRMED, probed |
| S2 † | `adapters/sqlglot.py:167-176` | The limit check reads the left operand of an arithmetic limit: `LIMIT 1+1000000` passes unchanged. `max_rows` is bypassed. | CONFIRMED, probed |
| S3 † | `adapters/sqlglot.py:168-171` | `FETCH FIRST n ROWS ONLY` raises `AttributeError`, not the guard's own error. It fails closed, but a caller catching the guard error crashes. | CONFIRMED, probed |
| S4 † | `adapters/sqlglot.py:66-92` | The deny list has gaps: the query-to-XML family, several remote-link, large-object, sequence, notify and server-file functions pass. | CONFIRMED, probed (one function re-run) |
| S5 | `adapters/sqlglot.py:146-153` | Schema names are compared lower-cased, so a distinct quoted mixed-case schema passes as the allowed one. | CONFIRMED, probed |

The module's docstring says the database role and a read-only transaction are the real defence,
and that is the right reading: a deny list of functions cannot be complete. The fixes are scope-aware
CTE resolution, a literal-integer limit rule, one error type, and an allow-list mode for functions.
Until S1 and S2 are fixed the guard should not be described as enforcing either bound.

### 6.4 Testing kit

| Id | Where | What happens | Mark |
|---|---|---|---|
| T1 | `testing/_chat.py:190,256-287`, `testing/_generator.py:217-226` | The stubs diverge from the real adapters: the stub chat never re-asks on validator problems and returns `ok` where the adapter returns `invalid`; the stub generator returns `ok` for a length finish where the adapter returns `truncated`. A consumer's tests pass on behaviour production does not have. `check_chat` has no validator case, so nothing catches it. | CONFIRMED by reading |
| T2 | `testing/conformance/_ports.py:50-79,102-190` | Several conformance checks pass a do-nothing implementation: an embedder or reranker that only fails, a citer with no claims, a grounder that never supports, a retriever that returns nothing. `check_tracer` never tests a sink that raises, which is why O1 and O3 pass it. | CONFIRMED by reading |
| T3 | `testing/conformance/_ports.py:226-234` | `check_limiter` is vacuous unless the factory sets a default of one, and a limiter that leaks a slot hangs the check with no timeout. | CONFIRMED by reading |
| T4 | `testing/pytest_plugin.py:46-58`, `testing/_live.py:40-89` | The live-request block is function-scoped and patches one HTTP client's transports. Session fixtures, other HTTP clients and subprocess transports are not blocked, and loopback is exempt by design, so a test still reaches a model server on the same machine. | CONFIRMED by reading |

Gaps: no test double for `Retriever`, `Grounder`, `Evaluator`, `Judge`, `Pricer`, `Limiter` or
`TokenCounter`, and no failing-tracer double. Every protocol in `ports` has a conformance check;
`evals.ClaimJudge`, `evals.LabelQueue` and `observability.Observation` have none.

### 6.5 Other adapters and the frozen copies

| Id | Where | What happens | Mark |
|---|---|---|---|
| L1 | `adapters/langfuse/experiments.py:152-164` | `record_rows` silently drops rows whose id matches no dataset item and counts only the matches, so it reports `ok` over a smaller denominator, the failure its own docstring says it prevents. | CONFIRMED by reading |
| L2 | `adapters/langfuse/prompt_source.py:178-180` | A malformed reply raises outside the guarded block, against the module's never-raise invariant. | CONFIRMED by reading |
| X1 | `adapters/optuna.py:189,202` | A trial whose objective is exactly 0.0 is read through `value or inf`, so a perfect trial ranks last. | CONFIRMED by reading |
| X2 | `market/_spec.py:157-169` | A non-numeric field makes `refusal` raise `TypeError` instead of returning a refusal. | CONFIRMED by reading |
| X3 | `market/_prune.py:138-142` | Pruning retires enabled rows absent from this process's registry; two processes with different registries sharing one mirror retire each other's rows. | CONFIRMED by reading |

The frozen copies are more entangled than section 2.13 shows. Live code importing the frozen
`learn`: `evals/calibration.py:40-41`, `evals/claims.py:35`, `evals/labels.py:33-34`,
`adapters/langfuse/labels.py:52-53`, three modules under `adapters/mlflow/`, and
`testing/conformance/_learning.py:30`. Importing the frozen `forecast`: `adapters/gepa.py:44` and
the four statistics adapters. Neither copy warns at import: the only notice that the code has
moved is a docstring. The parity test is skipped unless the successor packages are installed
(`tests/contract/test_moved_parity.py:22-23`), so the default suite does not hold the copies equal.

### 6.6 What section 6 adds to the ranking

Three themes, each a single piece of work:

1. **Never-raise is breached wherever consumer code is called back** (2.8, W6, O1 to O3). One
   rule fixes all of them: every call into a consumer hook, tracer or sink goes through one
   guarded helper that logs `llm_hook_failed` and returns. Then `check_tracer` gains a raising
   sink so the rule is held by a test.
2. **The streamed path reports less than the non-streamed path** (W3, W4, W7, W9, W10). Cost,
   usage, replay and failure phase are all wrong or missing on the path a conversation uses by
   default. Together with 2.3 and 2.9 this makes the conversation path the weakest part of the
   library for both grounding and accounting.
3. **Settings are not what the port says they are** (W1, W2, W14). For a self-hosted model the
   sampler is most of the control there is, and today a misspelled or unknown key vanishes. This
   is the defect behind the typed sampling gap in section 5.

Merged order of the first ten pieces of work, across sections 2 and 6:

1. The claim judge's unevidenced `supported` (2.1).
2. Guard every consumer callback (2.8, W6, O1 to O3).
3. Settings: warn on every dropped key, keep the connect bound (W1, W2).
4. `numbers_from_inputs` reads the system text (2.2).
5. Stubs match the adapters, and the conformance checks stop passing do-nothing implementations
   (T1, T2).
6. The streamed path: capture headers, count only this call's requests, keep usage on timeout
   (W3, W4, W7).
7. The SQL guard's two bypasses and its error type (S1 to S3).
8. Sandboxed templates (2.7).
9. The conversation path's grading input and deadline (2.3, 2.9).
10. The shared fact table, then the cited-answer generator (2.6, section 3).

## 7. Migration with groundwork

Checked on 2026-11-29 against the local groundwork checkout at `02ee900`.

- `learn` and `forecast` have already moved (to `learn-kit` and `honesty-stats`); the copies here
  are frozen and held equal by `tests/contract/test_moved_parity.py`. One live import still
  reaches the frozen copy (section 2.13).
- groundwork's `content-data` package depends on this library (`llm-ports>=1.26.0`) and imports
  four names from it: `provenance.ContentItem`, `provenance.DataClass`, `ports.Embedder` with
  `ports.Embedded`, and `prompts`. Its own `rag` module is one file of vector formatting. So the
  dependency today runs from groundwork to this library, not the other way.
- Consequences for the plan: anything built in sections 3 and 4 that `content-data` will consume
  (the shared fact table, chunk identity, `CitedAnswer` production, the gate's `unsupported`
  refusal) should be designed once, with `content-data`'s content contract in view, and not
  twice. Before building, decide where the grounding code lives after the migration: stays here
  and groundwork depends on it, or moves as its own groundwork package that both depend on. The
  `grounding` package imports nothing but `ports` value types, so it can move cleanly either way;
  `call.grounded` cannot, because it sits on the call path.

The target layout of the migration was not found written down in either repository and is
UNVERIFIED here. It is the first decision the plan needs.

### 7.1 Lift, do not design: what a consumer already runs

A read of one production consumer on 2026-11-29 found that several gaps in sections 3 to 5 are
already implemented there, in application code, wrapped around application specifics. The
consumer keeps the path-level list in its own planning notes; what matters here is the shape of
each, because the library should lift a shape that has run in production before it designs one.

| Gap in this document | What the consumer already has | Re-checked here |
|---|---|---|
| A `Citer` (section 3, item 1) | A `Citer` over its own `generate`: no chunks means no call; a per-call schema in which only the given chunk ids can be written; a validator and one re-ask; problems reported on the answer, never hidden; then each claim through a `Grounder`, failing soft. It writes the length cap inside the pattern, because a grammar-constrained server drops a separate maximum length when a pattern is set. | yes, read in full |
| One fact table (2.6) | One frozen fact type: id under the slot id law, family, source, kind, numeric or text value, rendered text, timestamp, link. A collector that turns a missing or old source into an explicit "stale" fact, so the model sees a dark input instead of a quiet one. A hash over the rendered table and a baseline of the previous table's values. | yes, read in full |
| The grounded path (section 4) | Three hand-wired copies of the seven stages, with a verdict vocabulary, scores for re-asks, dropped claims and belt hits, and a verifier variant in which a template stands unless a restyle passes shape and the number law. | no |
| A `Retriever` and fusion (section 3, item 6) | Embed, a hybrid reciprocal-rank pool wider than k, rerank to k, fall back to pool order on any rerank failure, and a guard for a reranker that returns one score for everything. Fusion is in the store's query today. | no |
| Citation grammar helper (section 3) | Closed-choice grammar builders: a literal of ids, a union of variants, a bounded pattern. Defined twice in the consumer. | no |
| Quote verification (section 3) | Keep an extracted item only if its quote is verbatim in the source and its value is in the quote by value, each abstention counted by name. | no |
| Self-consistency (section 5, item 4) | Two seeded samples of one role, merged field by field, abstaining where they disagree. | no |

Also found there and not in sections 3 to 5: a scheduled replay of a gold set through the
deployed judge whose trust is read only from a measurement taken under the current configuration
identity; a tool roster with an approval-token store; a spend cap beside the call cap; the server
half of the library's own grounder client; and two local overrides of library graders, one of
which (an echo check that blanks links before splitting sentences) is a library fix.

Consequence for the plan: phases 2 and 3 are lifts. Each is two pull requests, the library gaining
the generic core with its own tests, then the consumer deleting its copy. A lift is not finished
until the consumer's module is gone or is a re-export.

## 8. Plan

Five phases. Each is one or more pull requests that ship on their own; a later phase does not
block an earlier one. Numbers in brackets are the ranks in section 1.

**Phase 0: decide (no code).**

- Where grounding code lives after the migration (section 7). Everything in phases 2 and 3 is
  placed by this answer.
- What a gate means on the conversation path (section 2.3). One ADR.

**Phase 1: stop the wrong passes.** Small, independent fixes, each with a test that fails first.

- [1] An unevidenced `supported` or `derived` verdict abstains. Report the agreement figures on
  the gold set before and after in the pull request.
- One guarded helper for every consumer callback: hooks, tracers, sinks (2.8, W6, O1 to O3), and
  a raising sink in `check_tracer`. The span's `end` moves to a `finally` (O4).
- Every dropped setting warns; the connect bound survives the per-call timeout (W1, W2).
- The SQL guard: scope-aware CTE names, a literal-integer limit, one error type (S1 to S3).
- The stubs re-ask and truncate as the adapters do; `check_chat` gains a validator case; the
  conformance checks require one success from the implementation under test (T1 to T3).
- The remaining never-raise breaches (W11, W13, L2, X2), the dropped experiment rows (L1) and
  the zero objective (X1).
- [2] The grader input is the system text plus the prompt.
- [8] Templates render in a sandboxed environment; the pin tests prove the bytes do not move.
- [10] `on_scores` and `on_ok` are guarded; an `admit` hook that raises refuses.
- [12] The conversation loop is bounded by the deadline.
- [9] A wider number-word list for digit-free grammars; the README sentence is corrected.
- [16] `evals.claims` stops importing the frozen copy.
- [15], [17] and section 2.14: limits written into ADR-0003 and the docstrings; the trim loop.

**Phase 2: one fact table, then citations.**

- [6] `grounding.Fact` and its three projections. An ADR, because three public shapes converge.
- [3] The conversation path grades against the whole turn, then gains the final-answer gate
  phase 0 decided.
- [4] `rag.cite`: the id-enum schema, `GenerateCiter`, verification through a `Grounder` chain,
  rendering and its inverse check. Chunk identity and offsets from `rag.chunking`.
- [14] The print gate's `unsupported` refusal.
- The streamed path reports what the non-streamed path reports: headers captured, only this
  call's requests counted, usage kept on a timeout, the failure phase right, the new messages
  never lost (W3, W4, W5, W7, W10). Then record and replay for streamed and tool-using calls (W9).
- The frozen copies: a deprecation warning at import, the live imports moved to the successor
  packages, the parity test made a required leg (section 6.5). This is migration work and is
  placed by the phase 0 decision.

**Phase 3: the linked path.**

- [5] `call.grounded`, built on phase 2. Its guide replaces the hand-wiring the slots guide shows
  today, and its example asserts every stage's refusal.
- [13] Claim judging with bounded concurrency.

**Phase 4: control and retrieval.**

- [7] Log probabilities, typed sampling, direct grammar output, self-consistency, in the order of
  section 5. Each adds a capability word, so each is also a model-table change.
- [11] Rank fusion, the context packer, a reference `Retriever`, the wider metrics. A store
  adapter is a new optional extra and a separate decision.

What watches each fix once it ships: every item in phase 1 changes a number a consumer already
records (abstention rate, grader failure rate, the `llm_hook_failed` event, timeouts by phase).
The pull request for each names the number and the direction it should move, so a fix that did
nothing is visible in the consumer's own telemetry.

## 9. Not covered

- No live model was called. Every probe ran against stubs or pure functions.
- `learn` and `forecast` internals (frozen, moved).
- Performance, beyond what is noted in 2.10 and 2.11.
- The documentation site's prose, beyond the claims this file names.

## Appendix: probe outputs

Run on 2026-11-29 at `ad1b9e7` with `uv run python`, against the installed package. Numbering
matches the references above.

```text
1  slots.belt("We sold one item, a dozen more, half of them twice.", {})      -> 0
1b slots.belt("We sold three items.", {})                                      -> 1
2  numbers.loose("it was 15", numbers.digits("1,5"))                           -> []
3  numbers.loose("ratio .5", numbers.digits("5 items"))                        -> []
4  numbers.loose("change of -5%", numbers.digits("+5%"))                       -> []
5  numbers_from_inputs("Summarize the order.", {"text": "Total was 1284.50"})  -> failed,
   "numbers no input rendered: ['1284.5']" (the figure was in the system text only)
6  derive.recheck("px:last - px:open = 120.0 - 114.0 = 6.0", "6.0",
       facts={"px:last": 120.0, "px:open": 114.0})                             -> unchecked,
   "outside the grammar: 'px'"
6b derive.recheck("a - b = 120.0 - 114.0 = 6.0", "6.0",
       facts={"a": "120.0", "b": "114.0"})                                     -> unchecked,
   "'a - b' does not evaluate over the facts"
7  read_verdict(ask, {"label": "supported", "quote": "", "fact_ids": []},
       evidence="F1 revenue fell")                                             -> label supported,
   outcome judged
8  _env({}).from_string("{{ ''.__class__.__mro__[1].__subclasses__()|length }}").render()
                                                                               -> "770"
```
