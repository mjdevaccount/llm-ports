"""The learning side: distil a rule from outcomes, run it in shadow, promote it on a held-out bar.

1. `distill(examples)` groups labelled examples by their feature key (`ref["key"]`) and keeps a
   key only when its majority answer's exact lower bound reaches the bar: a rule table as data.
2. The consumer registers that table in a `learn.ModelRegistry` and points the `shadow` alias at
   it. `load_rules` then gives the lifecycle a shadow handler named `<rule>@<version>`, which
   answers beside the model on every request and never acts (`Cascade` records its answers).
3. `promote` reads the shadow answers recorded AFTER the candidate was registered (held out by
   construction: the candidate never saw them), pairs them with what turned out to be right,
   and holds the agreement to a declared `Bar` with `learn.gate.decide`:
   - `floor`: at least `min_n` paired held-out cases, else `insufficient` (hold);
   - `veto`: at most `max_looks` looks at one candidate, else `fail`;
   - `bar`: the one-sided Clopper-Pearson lower bound of agreement, at `alpha / max_looks`
     (the error split over the declared looks), at least `accuracy`.
   On `pass` it points the `active` alias at the candidate; anything else leaves the incumbent.
   Every look is one `RunLedger` row (kind `PROMOTION_KIND`, subject the candidate, params
   `look`). Only a look that could have promoted (`pass` or `fail`: the floor was met) spends
   one of the declared looks; a look below the floor tests nothing and spends none.

An unreadable store, registry or ledger is `could_not_run`: nothing is promoted on evidence that
could not be read, and a look that measured nothing does not spend a look.

Invariants:
    - Never raises for a store, registry or ledger failure.
    - Promotion reads a lower bound, never a point accuracy; a candidate with no held-out
      evidence is never promoted.

Rationale: ADR-0060.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from llm_ports.cascade.bounds import lower_bound
from llm_ports.cascade.handlers import Coded, Handlers, Label, load_rule
from llm_ports.cascade.runtime import answers_topic, shadow_topic, truth_topic
from llm_ports.cascade.telemetry import Tally
from llm_ports.learn import Example, ExampleStore, ModelRegistry, RunLedger, Source, Verdict, Written
from llm_ports.learn import gate as g
from llm_ports.learn.loop import record
from llm_ports.observability import EventHook, guarded_events

#: The ledger run kind of a promotion look.
PROMOTION_KIND = "cascade.promotion"
#: The registry aliases: the candidate in shadow, and the promoted rule.
SHADOW = "shadow"
ACTIVE = "active"
#: Events.
PROMOTED = "llm_cascade_promoted"
PROMOTION_REFUSED = "llm_cascade_promotion_refused"
#: What `promote` did.
Applied = Literal["promoted", "held", "rejected", "not_run", "alias_failed"]


@dataclass(frozen=True)
class Bar:
    """The declared promotion bar, fixed before the shadow period starts.

    Attributes:
        accuracy: The held-out agreement lower bound must reach this.
        min_n: The fewest paired held-out cases a verdict is read on.
        alpha: The chance a promotion clears the bar wrongly, over all `max_looks` looks.
        max_looks: How many times one candidate may be judged; each look spends `alpha / max_looks`.
        truth: Which label sources count as right, first wins: `outcome`, `human`, and only if
            listed, `model` (an accepted model answer).

    Raises:
        ValueError: A value outside its range, or no truth source.
    """

    accuracy: float
    min_n: int = 100
    alpha: float = 0.05
    max_looks: int = 5
    truth: tuple[Source, ...] = field(default=("outcome", "human"))

    def __post_init__(self) -> None:
        """Refuse a bar that could not be read."""
        if not 0.0 < self.accuracy < 1.0 or not 0.0 < self.alpha < 1.0:
            raise ValueError(f"accuracy and alpha must be in (0, 1): {self.accuracy!r}, {self.alpha!r}")
        if self.min_n < 1 or self.max_looks < 1 or not self.truth:
            raise ValueError("min_n and max_looks must be at least 1, and truth must name a source")

    def as_dict(self) -> dict[str, Any]:
        """Return the bar as a JSON-able mapping (a ledger row's params)."""
        return {
            "accuracy": self.accuracy,
            "min_n": self.min_n,
            "alpha": self.alpha,
            "max_looks": self.max_looks,
            "truth": list(self.truth),
        }


def distill(
    examples: Iterable[Example], *, min_n: int = 20, accuracy: float = 0.95, alpha: float = 0.05
) -> dict[str, Any]:
    """Return a rule table distilled from labelled examples, grouped by `ref["key"]`.

    Args:
        examples: The labels to learn from (outcomes, or accepted model answers); an example
            with no `key` in its `ref` is ignored.
        min_n: The fewest examples a key needs.
        accuracy: The lower bound the key's majority answer must reach.
        alpha: The one-sided error of each key's bound.

    Returns:
        `{"rules": {key: {"value", "confidence", "n"}}, "params": {...}}`: `confidence` is the
        key's lower bound. JSON-able, ready for `ModelRegistry.register`. Never raises.
    """
    by_key: dict[str, Counter[Label]] = {}
    for e in examples:
        key = e.ref.get("key")
        if key:
            by_key.setdefault(key, Counter())[e.value] += 1
    rules: dict[str, dict[str, Any]] = {}
    for key, votes in sorted(by_key.items()):
        n = sum(votes.values())
        value, k = votes.most_common(1)[0]
        bound = lower_bound(k, n, alpha)
        if n >= min_n and bound is not None and bound >= accuracy:
            rules[key] = {"value": value, "confidence": bound, "n": n}
    return {"rules": rules, "params": {"min_n": min_n, "accuracy": accuracy, "alpha": alpha}}


async def load_rules[Req](
    registry: ModelRegistry, rule: str, *, key: Callable[[Req], str | None], declared: float
) -> Handlers[Req, Label]:
    """Return the promoted rule as an active handler and the candidate as a shadow handler.

    The candidate is left out when it is the promoted version (one version, one handler).
    A registry that cannot be read gives handlers that cannot look (`load_rule`).
    """
    active: Coded[Req, Label] = await load_rule(registry, rule, alias=ACTIVE, key=key, declared=declared)
    shadow: Coded[Req, Label] = await load_rule(
        registry, rule, alias=SHADOW, key=key, declared=declared, state="shadow"
    )
    return Handlers([active] if shadow.name == active.name else [active, shadow])


@dataclass(frozen=True)
class Promotion:
    """One promotion look.

    Attributes:
        verdict: The gate's verdict on the candidate.
        candidate: `<rule>@<version>`; `<rule>@shadow` when no candidate could be read.
        applied: `promoted`, `held` (insufficient), `rejected` (fail), `not_run` (could not
            run), or `alias_failed` (passed, but the registry refused the alias move).
        recorded: The ledger's answer to the look's row.
    """

    verdict: Verdict
    candidate: str
    applied: Applied
    recorded: Written


def _pairs(examples: Iterable[Example], shadow: str, truth: tuple[Source, ...], since: Any) -> tuple[int, int, int]:
    """Return `(paired, agreed, undated)` over held-out shadow answers and their truth."""
    answers: dict[str, Label] = {}
    undated = 0
    right: dict[str, tuple[int, Label]] = {}
    for e in examples:
        if e.topic == shadow:
            if e.at is None:
                undated += 1
            elif e.at >= since:
                answers[e.subject] = e.value
        elif e.source in truth:
            rank = truth.index(e.source)
            if e.subject not in right or rank < right[e.subject][0]:
                right[e.subject] = (rank, e.value)
    paired = [s for s in answers if s in right]
    return len(paired), sum(1 for s in paired if answers[s] == right[s][1]), undated


async def _prior_look(ledger: RunLedger, candidate: str) -> int | str:
    """Return the looks already spent on `candidate` (a `pass` or `fail` row), or why it is unknown."""
    got = await ledger.latest(PROMOTION_KIND, subject=candidate, decisions=("pass", "fail"))
    if not got.ok:
        return f"ledger: {got.reason}"
    look = got.row.params.get("look", 0) if got.row is not None else 0
    return look if isinstance(look, int) and not isinstance(look, bool) else 0


async def promote(
    *,
    registry: ModelRegistry,
    ledger: RunLedger,
    store: ExampleStore,
    lifecycle: str,
    rule: str,
    bar: Bar,
    tally: Tally | None = None,
    on_event: EventHook | None = None,
) -> Promotion:
    """Judge the shadow candidate of `rule` once, and promote it when it clears `bar`.

    Args:
        registry: Where the candidate (alias `shadow`) and the promoted rule (alias `active`) live.
        ledger: Where the look is recorded, and where earlier looks are counted.
        store: The `ExampleStore` the lifecycle's `Cascade` records into.
        lifecycle: The lifecycle's name (its topics).
        rule: The registered rule's name.
        bar: The declared bar.
        tally: Counts `promoted` / `promotion_refused`; None counts nothing.
        on_event: The event hook; None logs to `llm_ports.cascade`.

    Returns:
        The look. Never raises for a store, registry or ledger failure.
    """
    emit = guarded_events(on_event, "llm_ports.cascade")
    got = await registry.by_alias(rule, SHADOW)
    version = got.version
    candidate = f"{rule}@{version.version}" if version is not None else f"{rule}@{SHADOW}"
    look, n, agreed, undated, verdict = 0, 0, 0, 0, None
    if not got.ok or version is None:
        verdict = g.could_not_run(
            PROMOTION_KIND, f"registry: {got.reason}" if not got.ok else "no candidate in shadow", subject=candidate
        )
    elif isinstance(prior := await _prior_look(ledger, candidate), str):
        verdict = g.could_not_run(PROMOTION_KIND, prior, subject=candidate)
    else:
        read = await store.examples(
            [shadow_topic(lifecycle, candidate), truth_topic(lifecycle), answers_topic(lifecycle)]
        )
        if not read.ok:
            verdict = g.could_not_run(PROMOTION_KIND, f"store: {read.reason}", subject=candidate)
        else:
            look = prior + 1
            n, agreed, undated = _pairs(read.examples, shadow_topic(lifecycle, candidate), bar.truth, version.at)
            bound = lower_bound(agreed, n, bar.alpha / bar.max_looks)
            clauses = [
                g.at_least("held_out_n", n, bar.min_n, role="floor"),
                g.at_most("look", look, bar.max_looks, role="veto"),
                g.at_least("agreement_lower_bound", bound, bar.accuracy),
            ]
            verdict = g.decide(PROMOTION_KIND, clauses, subject=candidate, unevaluated="insufficient")
    applied = await _apply(registry, rule, version.version if version is not None else 0, verdict)
    params = {
        "look": look if verdict.decision in ("pass", "fail") else None,
        "bar": bar.as_dict(),
        "lifecycle": lifecycle,
    }
    recorded = await record(
        ledger,
        PROMOTION_KIND,
        verdict,
        params=params,
        metrics={"n": n, "agreed": agreed, "undated": undated, "applied": applied},
    )
    _count(tally, emit, applied, candidate, verdict)
    return Promotion(verdict, candidate, applied, recorded)


async def _apply(registry: ModelRegistry, rule: str, version: int, verdict: Verdict) -> Applied:
    outcomes: Mapping[str, Applied] = {"insufficient": "held", "fail": "rejected", "could_not_run": "not_run"}
    if verdict.decision != "pass":
        return outcomes[verdict.decision]
    moved = await registry.set_alias(rule, ACTIVE, version)
    return "promoted" if moved.ok else "alias_failed"


def _count(tally: Tally | None, emit: EventHook, applied: Applied, candidate: str, verdict: Verdict) -> None:
    promoted = applied == "promoted"
    if tally is not None:
        tally.bump("promoted" if promoted else "promotion_refused")
    fields = {"candidate": candidate, "applied": applied, "decision": verdict.decision, "reason": verdict.reason}
    emit(logging.INFO, PROMOTED if promoted else PROMOTION_REFUSED, fields)


__all__ = [
    "ACTIVE",
    "PROMOTED",
    "PROMOTION_KIND",
    "PROMOTION_REFUSED",
    "SHADOW",
    "Applied",
    "Bar",
    "Promotion",
    "distill",
    "load_rules",
    "promote",
]
