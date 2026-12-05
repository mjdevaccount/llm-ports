---
status: accepted
date: 2026-12-05
---

# A request is answered by code first, a model only above a calibrated bar, and a rule is promoted only on a held-out bound

## Context and problem statement

The same lifecycle keeps being written around a model call:

1. deterministic checks first (is the input valid, does a rule or a stored answer already settle it);
2. a confidence decides: answer without a model, call the cheapest adequate model, escalate to a
   stronger one, or abstain;
3. the reply is held to acceptance checks;
4. the decision and, later, the outcome are recorded, and answers a model keeps getting right
   become rules that need no model.

Each copy decides "confident enough" its own way. In one, a rule's store went unreadable and the
rule read as "no answer", which looked like a quiet day. In another, a model's reply was accepted
on a point accuracy measured on the same cases that chose the threshold. In a third, nothing
counted how often the model was skipped, so a rule that stopped matching cost money for weeks
with no alarm.

The library already holds the parts each copy rebuilds: named outcomes on every call (ADR-0001),
acceptance gates on a role (ADR-0028), shadow gates declared beside the roles (ADR-0048), one
capacity ladder (ADR-0045, ADR-0053), and the learning-loop core: labelled examples, one gate
verdict, a run ledger and a model registry with aliases (ADR-0010, ADR-0016). What is missing is
the lifecycle that composes them, and the promotion path from model answers to coded rules.

## Decision drivers

- Code answers first whenever a coded handler is confident; the model is the fallback, not the
  default.
- Confidence is measured, not asserted: every bar is read off calibrated numbers with a stated
  error, and an unknown confidence never clears a bar.
- Abstaining is an answer. Nothing clears its bar → no value, said so, counted.
- "Could not look" (a store, registry or rule that could not be read) is never "confident" and
  never "no answer".
- Every decision and outcome lands as data in the stores the learning core already reads.
- A distilled rule acts only after a shadow period and a held-out bar declared in advance.
- The rates that say the lifecycle is healthy are visible from outside the process.
- Standard library only in the core: no numpy, scipy or new vendor (the `no-vendor-in-core`
  contract).

## Research (sources dated 2026-09-01 to 2026-12-05; read from abstracts and project metadata)

- **Cascades and routers.** Recent cascade work rates the escalation signal by the gain from
  escalating rather than by the cheap model's error alone ("Signed Rescue Routing",
  arXiv 2609.07786; "EpiArb", arXiv 2611.39382), and finds that escalated requests cost more
  tokens than an averaged break-even assumes (Zenodo 10.5281/zenodo.23504233). Multi-stage
  routing with commit / continue / defer and finite-sample selective-risk guarantees
  (arXiv 2612.02027) is the closest published shape to this lifecycle. The router libraries that
  are still maintained route on embedding similarity or on cost and latency, and none has
  abstention as a first-class outcome. RouteLLM (last push 2024-08) is lineage only.
- **Selective prediction and abstention.** For abstaining, what matters is how confidences rank
  against each other, not how close they are to 0 or 1 (arXiv 2611.25292). Thresholds should be
  set from an upper confidence bound on the error among accepted answers on held-out data, not
  from a point estimate.
- **Conformal and risk control.** Choosing the threshold that looks best on the calibration set
  can break the target error among accepted answers (arXiv 2611.21384). Multi-stage cascades
  certify each stage on a split kept apart from the one that chose it (arXiv 2611.11114). The
  Python libraries (MAPIE 1.6, crepes 0.9) depend on numpy; TorchCP is LGPL and needs PyTorch.
- **Semantic caching.** A loose fixed similarity threshold serves wrong answers on a large share
  of hits (arXiv 2611.40702), and a near-miss question can score higher than a true paraphrase
  (Zenodo 10.5281/zenodo.23667255). Error-budgeted caches keep a ledger of realised errors and
  feed it from free labels on every call (arXiv 2611.02498). A similarity hit needs its own
  calibrated bar, and an exact key does not.
- **Distilling model outputs into rules.** A production rules → distilled student → model cascade
  reports precision with an interval at a stated coverage, and names a silent failure: training
  only on escalated cases shifts the distribution under the student (IEEE Xplore 11807441).
  Model-written executable rule programs can agree with human assessors as well as a model judge
  (arXiv 2611.24849).
- **Shadow and promotion.** A plain sequential probability-ratio test loses its guarantee under
  repeated checks, and anytime-valid tests fix that (arXiv 2611.26413; PMLR v306). "Keep it if
  the score went up", repeated, is p-hacking.
- **Guardrail frameworks.** Guardrails AI, NeMo Guardrails, pydantic-ai output validators, and
  LLM Guard (archived) validate around the call. None has a coded handler that answers first and
  is shadow-promoted.

## Considered options

1. Adopt a router or guardrail framework as the lifecycle.
2. Depend on a conformal library (MAPIE, crepes) for the bounds.
3. A new `llm_ports.cascade` package that composes the existing seams. It adds a stdlib exact
   binomial bound, uses the `learn` core for every record, verdict and promotion, and the call
   path's `Generated` for every model rung.

## Decision outcome

Option 3. Options 1 and 2 are rejected:

- None of the frameworks has the coded-first and promotion half.
- Each would add a vendor tree to the core.
- The arithmetic needed (an exact binomial bound and a fixed-sequence scan) is short `math` code.

### What is integrated

- `learn` stores and ledger. Every decision is one `RunLedger` row (`cascade.decision`). Accepted
  model answers, shadow answers and outcomes go to a `WritableExampleStore` under three topics per
  lifecycle (`<name>:answer`, `<name>:shadow:<handler>`, `<name>:truth`), so the JSON-lines and
  in-memory stores, and any consumer adapter, work unchanged.
- `learn.gate.decide`. The promotion verdict and the health verdict are ordinary `Verdict`s. A
  sample floor is a `floor`, the look cap is a `veto`, and the bound is a `bar`.
- `learn.loop.record` records each promotion look.
- `learn.ModelRegistry` holds a rule as data. The `shadow` alias is the candidate and `active` is
  the promoted rule, so promotion is an alias move with every move on the record.
- `ports.Generated` is what a model rung returns. A `gated` or `unavailable` outcome (the capacity
  ladder's refusal, ADR-0045) escalates as "could not serve". Any other non-`ok` outcome, a role
  gate's refusal included (ADR-0028), escalates as "rejected".
- `observability.guarded_events` delivers the lifecycle's events. A consumer hook that raises
  never breaks a request (ADR-0036).

### What is built

- `cascade.ladder`. `Lifecycle` and `Rung`; `resolve` runs checks, shadow handlers, active coded
  handlers, then model rungs, and abstains when nothing clears its bar:
  - A coded answer is read at the LOWER of its own confidence and its handler's declared one.
  - A rung's reply is read at its calibrated confidence against `accept_at`.
  - Shadow handlers run on every request that passed the checks, not only on escalations, so a
    candidate is measured on all traffic. The distillation study names escalation-only data as a
    silent shift.
- `cascade.handlers`:
  - `Coded` and `Handlers`: a registry of handlers, each with a declared confidence and a state
    (`active` or `shadow`).
  - `TableRule`: a rule as data over a consumer feature key.
  - `StoredAnswers`: an exact-key cache over an `ExampleStore`, trusting `outcome` and `human`
    labels and abstaining on disagreement.
  - `load_rule`: a rule loaded from a registry alias.

  A store or registry that cannot be read yields `CouldNotLook` on every request. Semantic
  (similarity) caching is left to a consumer handler with its own calibrated `declared`, because
  the research shows one similarity threshold is not a confidence.
- `cascade.bounds`:
  - Exact one-sided Clopper-Pearson bounds, from a continued-fraction incomplete beta function.
  - `calibrate`: the lowest threshold on a grid declared before the data is read (steps of 0.01)
    whose accepted error is certified at most `max_error`. Testing runs strictest first and stops
    at the first failure (fixed-sequence testing, the learn-then-test shape). Thresholds too thin
    to certify even with no error are skipped, a choice made from the scores alone.
- `cascade.promote`:
  - `distill` keeps a feature key only when its majority answer's lower bound clears the bar.
  - `promote` reads only shadow answers AND truth recorded after the candidate was registered, so
    both are held out by construction, even when a request id repeats. A time that cannot be
    compared with the registration (none, or no time zone against one) is counted as undated and
    left out. It pairs them with truth (`outcome`, `human`; an accepted model
    answer only when the bar lists `model`) and decides on three clauses:
    - `held_out_n >= min_n` (floor);
    - `look <= max_looks` (veto);
    - the agreement lower bound at `alpha / max_looks` (a Bonferroni split over the declared
      looks, which keeps repeated looks honest) `>= accuracy` (bar).

    The look is recorded BEFORE the alias moves, with what the verdict `intended`: a pass whose
    row did not land moves nothing (`record_failed`), so no promotion exists without its record,
    and a move that then fails is a second row (`alias_failed`), counted when it cannot land.
    Every time the pairing could have used being incomparable is `could_not_run`, not "too few
    cases". A store, registry or ledger that raises instead of answering reads as unreadable. Only `pass` and `fail` spend a
    look. Every spent look carries its bar; a later look under another bar, or a spent look with
    no readable count, is `could_not_run` (a new bar needs a new candidate). An unreadable store,
    registry or ledger is `could_not_run` and spends no look.
- `cascade.runtime.Cascade` binds a lifecycle to its ledger, store and event hook. It counts every
  resolution before recording it, so a dead sink cannot hide a decision. A record that does not
  land, or loses its key or label because the key or label function raised, is counted
  (`record_failed`), emitted and said on the resolution. A model rung that could not be served is
  emitted per step (`llm_cascade_rung_unavailable`).
- `cascade.telemetry`:
  - `Tally.snapshot()` holds monotonic counters: the routes, `model_calls`, `unavailable` rung
    calls, `could_not_look`, the shadow answers and their agreement, `record_failed`, and
    promotions, plus a random per-process `epoch`.
  - `window` gives the counts between two snapshots, and None across a restart (another epoch).
  - `fold` gives the same counts from the decision rows, for a watcher holding only the ledger.
  - `rates` gives the no-model, model, abstain and invalid rates over every request (a check that
    refuses everything drives the no-model rate to zero instead of hiding), and the share of model
    calls that could not be served; None with no requests.
  - `health` is a `Verdict` that reads `fail` when the no-model rate falls below a floor or the
    abstain rate rises above a ceiling (optionally, the unserved share above a ceiling),
    `insufficient` on too few requests, and `could_not_run`
    without counts. An outside watcher runs it over published snapshots or the decision rows.

### Rejected

- A plain SPRT or "promote when the point accuracy is above the bar": not valid under repeated
  looks.
- Promotion on agreement with the model alone by default: a rule that copies a model's systematic
  error would pass. `model` truth is opt-in on the `Bar`.
- A lifecycle-owned semantic cache: one similarity threshold can be inverted.
- Recording coded answers as labels: a rule's own answer is not evidence that it is right.

### Consequences

- Good: one lifecycle, one meaning of "confident", one verdict shape; a coded answer costs zero
  model calls and says so; abstaining is counted, not hidden.
- Good: a rule's whole life is on the record: registered, shadowed, every look, promoted.
- Neutral: confidence functions, feature keys and the bar's numbers are the consumer's; the
  library certifies them and does not choose them.
- Bad: the Bonferroni split is conservative; a consumer with many looks waits longer for a
  promotion. An anytime-valid e-process is the upgrade path if that bites.
- Bad: `StoredAnswers` reads a whole topic per request through the `ExampleStore` port; a large
  store needs a consumer adapter that filters by subject.

### Follow-ups: one-off copies of this lifecycle to move onto `cascade`

These are listed by role, because they live in private consumer code:

1. A pre-tool-use triage hook that asks a small model whether to block. It already counts
   "would block" and "disagreed" in shadow. Its deterministic patterns become `Coded` handlers;
   its small model becomes a `Rung`; its shadow counters become `Tally`.
2. A deterministic pull-request verdict script that answers "why is this waiting" from CI and
   review state before any model is asked. Each verdict rule becomes a `Coded` handler with a
   declared confidence, and the cases it cannot settle become the rung's input.
3. A calibrated decision use case that turns a calibrated probability into act / abstain. Its
   abstain path becomes the lifecycle's `abstain` route, and its threshold is re-certified with
   `bounds.calibrate`.

A hook in the grounding package (a grounded call as a `Rung` with its citation verdict as a reply
check) is not part of this change; it composes through `Rung.checks` as is.
