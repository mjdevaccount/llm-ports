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
   `look`, metrics `intended`: what the verdict asks for, before the alias moves). Only a look that could have promoted (`pass` or `fail`: the floor was met) spends
   one of the declared looks; a look below the floor tests nothing and spends none.

An unreadable store, registry or ledger is `could_not_run`: nothing is promoted on evidence that
could not be read, and a look that measured nothing does not spend a look. A look count that
cannot be read, or a bar changed between looks at one candidate, is `could_not_run` too: either
would let a candidate spend more error than its bar declares. Both sides of a held-out pair (the
shadow answer and its truth) must be dated at or after the candidate's registration; an undated
or incomparable time is not held out. The look's row lands BEFORE the alias moves, so a promotion
never exists without its record.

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
from datetime import datetime
from typing import Any, Literal

from llm_ports.cascade._guard import guarded
from llm_ports.cascade.bounds import lower_bound
from llm_ports.cascade.handlers import Coded, Handlers, Label, load_rule
from llm_ports.cascade.runtime import RECORD_FAILED, answers_topic, shadow_topic, truth_topic
from llm_ports.cascade.telemetry import Tally
from llm_ports.learn import (
    Example,
    ExamplesRead,
    ExampleStore,
    ModelRegistry,
    RowRead,
    RunLedger,
    Source,
    Verdict,
    VersionRead,
    Written,
)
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
Applied = Literal["promoted", "held", "rejected", "not_run", "alias_failed", "record_failed"]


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
        if isinstance(key, str):  # "" is a key too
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
            run), `alias_failed` (passed, but the registry refused the alias move), or
            `record_failed` (passed, but its row did not land, so nothing was promoted).
        recorded: The ledger's answer to the look's row.
    """

    verdict: Verdict
    candidate: str
    applied: Applied
    recorded: Written


def _after(at: datetime | None, since: datetime) -> bool | None:
    """True when `at` is at or after `since`; None when it cannot be told (no time, or mixed time zones)."""
    if at is None:
        return None
    try:
        return at >= since
    except TypeError:  # an offset-naive time against an aware one: not provably held out
        return None


def _pairs(
    examples: Iterable[Example], shadow: str, truth: tuple[Source, ...], since: datetime
) -> tuple[int, int, int]:
    """Return `(paired, agreed, undated)` over held-out shadow answers and held-out truth.

    Both sides must be recorded at or after `since`: a label from before the candidate existed
    may be one it was distilled from, even under a repeated request id.
    """
    answers: dict[str, Label] = {}
    right: dict[str, tuple[int, Label]] = {}
    undated = 0
    for e in examples:
        after = _after(e.at, since)
        if after is None:
            undated += 1
        elif not after:
            continue
        elif e.topic == shadow:
            answers[e.subject] = e.value
        elif e.source in truth:
            rank = truth.index(e.source)
            if e.subject not in right or rank < right[e.subject][0]:
                right[e.subject] = (rank, e.value)
    paired = [s for s in answers if s in right]
    return len(paired), sum(1 for s in paired if answers[s] == right[s][1]), undated


async def _prior(ledger: RunLedger, candidate: str, bar: Bar) -> int | str:
    """Return the looks already spent on `candidate`, or why they cannot be counted.

    A spent look is a `pass` or `fail` row. Its `look` must be a whole count and its `bar` the same
    bar: a bar changed between looks would spend more error than either declares.
    """
    got = await guarded(
        lambda: ledger.latest(PROMOTION_KIND, subject=candidate, decisions=("pass", "fail")),
        lambda why: RowRead(None, "unavailable", why),
    )
    if not got.ok:
        return f"ledger: {got.reason}"
    if got.row is None:
        return 0
    look, held = got.row.params.get("look"), got.row.params.get("bar")
    if isinstance(look, bool) or not isinstance(look, int) or look < 1:
        return f"ledger: the last spent look of {candidate} holds no look count ({look!r})"
    if not isinstance(held, Mapping) or dict(held) != bar.as_dict():
        return f"the bar changed after look {look} of {candidate}; a new bar needs a new candidate"
    return look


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

    The look's row is written BEFORE the alias moves: a pass whose row did not land promotes
    nothing (`record_failed`), so no promotion exists without its record.

    Args:
        registry: Where the candidate (alias `shadow`) and the promoted rule (alias `active`) live.
        ledger: Where the look is recorded, and where earlier looks are counted.
        store: The `ExampleStore` the lifecycle's `Cascade` records into.
        lifecycle: The lifecycle's name (its topics).
        rule: The registered rule's name.
        bar: The declared bar; the same bar for every look at one candidate.
        tally: Counts `promoted` / `promotion_refused` / `record_failed`; None counts nothing.
        on_event: The event hook; None logs to `llm_ports.cascade`.

    Returns:
        The look. Never raises for a store, registry or ledger failure.
    """
    emit = guarded_events(on_event, "llm_ports.cascade")
    got = await guarded(lambda: registry.by_alias(rule, SHADOW), lambda why: VersionRead(None, "unavailable", why))
    version = got.version
    candidate = f"{rule}@{version.version}" if version is not None else f"{rule}@{SHADOW}"
    look, n, agreed, undated = 0, 0, 0, 0
    if not got.ok or version is None:
        reason = f"registry: {got.reason}" if not got.ok else "no candidate in shadow"
        verdict = g.could_not_run(PROMOTION_KIND, reason, subject=candidate)
    elif isinstance(prior := await _prior(ledger, candidate, bar), str):
        verdict = g.could_not_run(PROMOTION_KIND, prior, subject=candidate)
    else:
        topics = [shadow_topic(lifecycle, candidate), truth_topic(lifecycle), answers_topic(lifecycle)]
        read = await guarded(lambda: store.examples(topics), lambda why: ExamplesRead((), "unavailable", why))
        if read.ok:
            n, agreed, undated = _pairs(read.examples, shadow_topic(lifecycle, candidate), bar.truth, version.at)
        if not read.ok:
            verdict = g.could_not_run(PROMOTION_KIND, f"store: {read.reason}", subject=candidate)
        elif n == 0 and undated:  # every time that could pair was unreadable: not "too few cases"
            why = f"{undated} example time(s) could not be compared with the candidate's registration"
            verdict = g.could_not_run(PROMOTION_KIND, why, subject=candidate)
        else:
            look = prior + 1
            bound = lower_bound(agreed, n, bar.alpha / bar.max_looks)
            clauses = [
                g.at_least("held_out_n", n, bar.min_n, role="floor"),
                g.at_most("look", look, bar.max_looks, role="veto"),
                g.at_least("agreement_lower_bound", bound, bar.accuracy),
            ]
            verdict = g.decide(PROMOTION_KIND, clauses, subject=candidate, unevaluated="insufficient")
    spent = verdict.decision in ("pass", "fail")
    params = {"look": look if spent else None, "bar": bar.as_dict(), "lifecycle": lifecycle}
    applied: Applied = _INTENDED[verdict.decision]
    metrics = {"n": n, "agreed": agreed, "undated": undated, "intended": applied}
    recorded = await record(ledger, PROMOTION_KIND, verdict, params=params, metrics=metrics)
    if not recorded.ok:
        _record_failed(tally, emit, candidate, recorded)
    if verdict.decision == "pass" and version is not None:
        moving = _Move(registry, ledger, rule, version.version, candidate, tally, emit)
        applied = await moving.apply(recorded, params)
    _count(tally, emit, applied, candidate, verdict)
    return Promotion(verdict, candidate, applied, recorded)


#: What each decision does, before the alias move.
_INTENDED: Mapping[str, Applied] = {
    "pass": "promoted",
    "insufficient": "held",
    "fail": "rejected",
    "could_not_run": "not_run",
}


@dataclass(frozen=True)
class _Move:
    """The `active` alias move that follows a pass."""

    registry: ModelRegistry
    ledger: RunLedger
    rule: str
    version: int
    candidate: str
    tally: Tally | None
    emit: EventHook

    async def apply(self, recorded: Written, params: Mapping[str, Any]) -> Applied:
        """Move the alias for a recorded pass; a failed move is recorded (and a failed record counted)."""
        if not recorded.ok:
            return "record_failed"
        moved = await guarded(
            lambda: self.registry.set_alias(self.rule, ACTIVE, self.version),
            lambda why: Written(0, "unavailable", why),
        )
        if moved.ok:
            return "promoted"
        failed = g.could_not_run(PROMOTION_KIND, f"alias move failed: {moved.reason}", subject=self.candidate)
        row = await record(
            self.ledger, PROMOTION_KIND, failed, params={**params, "look": None}, metrics={"intended": "alias_failed"}
        )
        if not row.ok:
            _record_failed(self.tally, self.emit, self.candidate, row)
        return "alias_failed"


def _record_failed(tally: Tally | None, emit: EventHook, candidate: str, recorded: Written) -> None:
    if tally is not None:
        tally.bump("record_failed")
    emit(
        logging.WARNING,
        RECORD_FAILED,
        {"candidate": candidate, "where": f"ledger: {recorded.outcome}: {recorded.reason}"},
    )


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
