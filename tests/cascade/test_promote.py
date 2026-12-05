"""promote: distil, shadow, and promote only above a declared held-out bar."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from llm_ports.cascade import Bar, Cascade, Tally, distill, load_rules, resolve
from llm_ports.cascade.promote import ACTIVE, PROMOTION_KIND, SHADOW, promote
from llm_ports.cascade.runtime import answers_topic, shadow_topic, truth_topic
from llm_ports.learn import Example, ExamplesRead, RowRead, Source, VersionRead, Written
from llm_ports.learn.registry import MemoryModelRegistry
from llm_ports.learn.stores import MemoryExampleStore, MemoryRunLedger
from tests.cascade._fixtures import Model, Ticket, lifecycle, ok, rung, ticket_kind

T0 = datetime(2026, 1, 1, tzinfo=UTC)
LIFE = "tickets"


def _registered_at() -> datetime:
    return datetime.now(UTC)


async def _candidate(reg: MemoryModelRegistry) -> str:
    await reg.register("queues", model={"rules": {"billing": {"value": "billing"}}})
    await reg.set_alias("queues", SHADOW, 1)
    return "queues@1"


def _held_out(
    store: MemoryExampleStore, candidate: str, n: int, wrong: int, *, at: datetime, prefix: str = "r"
) -> None:
    for i in range(n):
        sid = f"{prefix}{i}"
        store.items.append(Example(shadow_topic(LIFE, candidate), sid, "billing", "judge", candidate, at))
        right = "access" if i < wrong else "billing"
        store.items.append(Example(truth_topic(LIFE), sid, right, "outcome", "", at))


def test_distill_keeps_only_keys_whose_lower_bound_clears() -> None:
    def ex(key: str, value: str, i: int) -> Example:
        return Example(truth_topic(LIFE), f"{key}{i}", value, "outcome", ref={"key": key})

    examples = [ex("billing", "billing", i) for i in range(60)]
    examples += [ex("access", "access" if i % 5 else "security", i) for i in range(60)]
    examples += [ex("rare", "rare", i) for i in range(5)]
    examples += [Example(LIFE, "nokey", "x", "outcome"), Example(LIFE, "k", "x", "outcome", ref={"other": "x"})]
    table = distill(examples, min_n=20, accuracy=0.9)
    assert list(table["rules"]) == ["billing"]
    entry = table["rules"]["billing"]
    assert entry["value"] == "billing" and entry["n"] == 60 and 0.9 < entry["confidence"] < 1.0


async def test_a_promotion_is_refused_below_the_bar_and_allowed_above_it() -> None:
    bar = Bar(accuracy=0.95, min_n=100)
    for wrong, decision, applied in ((12, "fail", "rejected"), (0, "pass", "promoted")):
        reg, ledger, store, tally = MemoryModelRegistry(), MemoryRunLedger(), MemoryExampleStore(), Tally()
        cand = await _candidate(reg)
        _held_out(store, cand, 200, wrong, at=_registered_at() + timedelta(seconds=1))
        got = await promote(
            registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=bar, tally=tally
        )
        assert (got.verdict.decision, got.applied, got.candidate) == (decision, applied, cand)
        active = (await reg.by_alias("queues", ACTIVE)).version
        assert (active is not None) == (decision == "pass")
        assert got.recorded.ok and ledger.rows[-1].kind == PROMOTION_KIND and ledger.rows[-1].params["look"] == 1
        assert tally.snapshot()["promoted" if decision == "pass" else "promotion_refused"] == 1


async def test_too_few_held_out_cases_hold_and_pre_registration_answers_do_not_count() -> None:
    reg, ledger, store = MemoryModelRegistry(), MemoryRunLedger(), MemoryExampleStore()
    cand = await _candidate(reg)
    _held_out(store, cand, 500, 0, at=T0)  # before the candidate existed: not held out
    _held_out(store, cand, 50, 0, at=_registered_at() + timedelta(seconds=1))
    store.items.append(Example(shadow_topic(LIFE, cand), "undated", "billing", "judge"))
    got = await promote(
        registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.9, min_n=100)
    )
    assert (got.verdict.decision, got.applied, got.verdict.blocker) == ("insufficient", "held", "held_out_n")
    assert (await reg.by_alias("queues", ACTIVE)).version is None


async def test_model_answers_count_as_truth_only_when_declared() -> None:
    reg, store = MemoryModelRegistry(), MemoryExampleStore()
    cand = await _candidate(reg)
    at = _registered_at() + timedelta(seconds=1)
    for i in range(150):
        store.items.append(Example(shadow_topic(LIFE, cand), f"r{i}", "billing", "judge", cand, at))
        store.items.append(Example(answers_topic(LIFE), f"r{i}", "billing", "model", "small", at))
    strict = await promote(
        registry=reg, ledger=MemoryRunLedger(), store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.9)
    )
    assert strict.applied == "held"
    loose = Bar(0.9, truth=("outcome", "model"))
    got = await promote(registry=reg, ledger=MemoryRunLedger(), store=store, lifecycle=LIFE, rule="queues", bar=loose)
    assert got.applied == "promoted"


async def test_looks_are_capped_and_a_look_below_the_floor_spends_none() -> None:
    reg, ledger, store = MemoryModelRegistry(), MemoryRunLedger(), MemoryExampleStore()
    cand = await _candidate(reg)
    _held_out(store, cand, 30, 0, at=_registered_at() + timedelta(seconds=1))
    thin = Bar(0.9, min_n=100, max_looks=1)
    seen = [
        await promote(registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=thin)
        for _ in range(3)
    ]
    assert [p.applied for p in seen] == ["held", "held", "held"]
    assert [r.params["look"] for r in ledger.rows] == [None, None, None]
    _held_out(store, cand, 200, 30, at=_registered_at() + timedelta(seconds=1), prefix="s")
    bar = Bar(0.9, min_n=100, max_looks=2)
    seen = [
        await promote(registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=bar)
        for _ in range(3)
    ]
    assert [p.applied for p in seen] == ["rejected", "rejected", "rejected"]
    assert [p.verdict.blocker for p in seen] == ["agreement_lower_bound", "agreement_lower_bound", "look"]
    assert [r.params["look"] for r in ledger.rows[3:]] == [1, 2, 3]


class DarkStore:
    async def examples(
        self, topics: Sequence[str], *, since: datetime | None = None, source: Source | None = None
    ) -> ExamplesRead:
        return ExamplesRead((), "unavailable", "down")


class DarkLedger(MemoryRunLedger):
    async def latest(self, kind: str, **_: Any) -> RowRead:
        return RowRead(None, "unavailable", "down")


class DarkRegistry(MemoryModelRegistry):
    async def by_alias(self, name: str, alias: str) -> VersionRead:
        return VersionRead(None, "unavailable", "down")


class StuckRegistry(MemoryModelRegistry):
    async def set_alias(self, name: str, alias: str, version: int) -> Written:
        if alias == ACTIVE:
            return Written(0, "unavailable", "read-only")
        return await super().set_alias(name, alias, version)


async def test_unreadable_evidence_never_promotes_and_spends_no_look() -> None:
    bar = Bar(0.9, min_n=10)
    good = MemoryExampleStore()
    reg = MemoryModelRegistry()
    cand = await _candidate(reg)
    _held_out(good, cand, 200, 0, at=_registered_at() + timedelta(seconds=1))
    ledger = MemoryRunLedger()
    dark = await promote(registry=reg, ledger=ledger, store=DarkStore(), lifecycle=LIFE, rule="queues", bar=bar)
    assert (dark.verdict.decision, dark.applied) == ("could_not_run", "not_run")
    assert ledger.rows[-1].params["look"] is None
    blind = await promote(registry=reg, ledger=DarkLedger(), store=good, lifecycle=LIFE, rule="queues", bar=bar)
    assert blind.applied == "not_run" and "ledger" in blind.verdict.reason
    lost = await promote(registry=DarkRegistry(), ledger=ledger, store=good, lifecycle=LIFE, rule="queues", bar=bar)
    assert lost.applied == "not_run" and lost.candidate == "queues@shadow"
    empty = await promote(
        registry=MemoryModelRegistry(), ledger=ledger, store=good, lifecycle=LIFE, rule="queues", bar=bar
    )
    assert empty.verdict.reason == "no candidate in shadow"
    assert (await reg.by_alias("queues", ACTIVE)).version is None
    # the store comes back: the first measured look is look 1
    back = await promote(registry=reg, ledger=ledger, store=good, lifecycle=LIFE, rule="queues", bar=bar)
    assert back.applied == "promoted" and ledger.rows[-1].params["look"] == 1


async def test_a_pass_the_registry_will_not_apply_is_said() -> None:
    reg, store = StuckRegistry(), MemoryExampleStore()
    cand = await _candidate(reg)
    _held_out(store, cand, 200, 0, at=_registered_at() + timedelta(seconds=1))
    got = await promote(
        registry=reg, ledger=MemoryRunLedger(), store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.9)
    )
    assert (got.verdict.decision, got.applied) == ("pass", "alias_failed")


@pytest.mark.parametrize(
    "kwargs",
    [{"accuracy": 1.0}, {"accuracy": 0.9, "alpha": 0.0}, {"accuracy": 0.9, "min_n": 0}, {"accuracy": 0.9, "truth": ()}],
)
def test_a_bar_is_checked(kwargs: Mapping[str, Any]) -> None:
    with pytest.raises(ValueError):
        Bar(**kwargs)


async def test_the_whole_loop_shadow_then_promoted_answers_without_a_model() -> None:
    reg, ledger, store = MemoryModelRegistry(), MemoryRunLedger(), MemoryExampleStore()
    model = Model(ok("billing"))
    billing = [Ticket(f"b{i}", "invoice", kind="billing") for i in range(200)]
    # 1. the model answers; outcomes confirm; a rule is distilled and registered in shadow
    cascade = Cascade(lifecycle(rungs=(rung("small", model),)), ledger=ledger, examples=store)
    for t in billing[:80]:
        await cascade.run(t)
        await cascade.outcome(t, "billing")
    truth = (await store.examples([truth_topic(LIFE)])).examples
    table = distill(truth, min_n=20, accuracy=0.9)
    await reg.register("queues", model=table)
    await reg.set_alias("queues", SHADOW, 1)
    # 2. shadow: the rule answers beside the model, never instead of it
    handlers = await load_rules(reg, "queues", key=ticket_kind, declared=0.95)
    assert [h.state for h in handlers.all] == ["active", "shadow"]
    shadowed = Cascade(lifecycle(*handlers.all, rungs=(rung("small", model),)), ledger=ledger, examples=store)
    for t in billing[80:]:
        res = await shadowed.run(t)
        assert res.route == "model" and res.shadow == {"queues@1": "billing"}
        await shadowed.outcome(t, "billing")
    calls = model.calls
    # 3. promotion clears the held-out bar; the promoted rule answers with zero model calls
    got = await promote(
        registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.95, min_n=100)
    )
    assert got.applied == "promoted", got.verdict.reason
    promoted = await load_rules(reg, "queues", key=ticket_kind, declared=0.95)
    assert [(h.name, h.state) for h in promoted.all] == [("queues@1", "active")]
    res = await resolve(
        lifecycle(*promoted.all, rungs=(rung("small", model),)), Ticket("new", "invoice", kind="billing")
    )
    assert (res.route, res.value, res.model_calls, model.calls) == ("coded", "billing", 0, calls)


class FullLedger(MemoryRunLedger):
    async def append(self, kind: str, **_: Any) -> Written:
        return Written(0, "unavailable", "full")


async def test_a_pass_whose_record_did_not_land_promotes_nothing() -> None:
    reg, store, tally = MemoryModelRegistry(), MemoryExampleStore(), Tally()
    cand = await _candidate(reg)
    _held_out(store, cand, 200, 0, at=_registered_at() + timedelta(seconds=1))
    seen: list[str] = []
    got = await promote(
        registry=reg,
        ledger=FullLedger(),
        store=store,
        lifecycle=LIFE,
        rule="queues",
        bar=Bar(0.9),
        tally=tally,
        on_event=lambda _lvl, event, _f: seen.append(event),
    )
    assert (got.verdict.decision, got.applied, got.recorded.ok) == ("pass", "record_failed", False)
    assert (await reg.by_alias("queues", ACTIVE)).version is None
    snap = tally.snapshot()
    assert (snap["record_failed"], snap["promoted"], snap["promotion_refused"]) == (1, 0, 1)
    assert "llm_cascade_record_failed" in seen


async def test_a_changed_bar_or_an_unreadable_look_count_cannot_be_judged() -> None:
    from dataclasses import replace

    reg, ledger, store = MemoryModelRegistry(), MemoryRunLedger(), MemoryExampleStore()
    cand = await _candidate(reg)
    _held_out(store, cand, 200, 30, at=_registered_at() + timedelta(seconds=1))
    bar = Bar(0.95, min_n=100)
    first = await promote(registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=bar)
    assert first.applied == "rejected" and ledger.rows[-1].params["look"] == 1
    looser = await promote(registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.8))
    assert (looser.verdict.decision, looser.applied) == ("could_not_run", "not_run")
    assert "bar changed" in looser.verdict.reason
    assert (await reg.by_alias("queues", ACTIVE)).version is None
    for bad in ("1", True, 0, None):
        tampered = MemoryRunLedger()
        tampered.rows.append(replace(ledger.rows[0], params={**ledger.rows[0].params, "look": bad}))
        got = await promote(registry=reg, ledger=tampered, store=store, lifecycle=LIFE, rule="queues", bar=bar)
        assert got.applied == "not_run" and "no look count" in got.verdict.reason, bad


async def test_truth_recorded_before_the_candidate_never_pairs_even_under_a_reused_id() -> None:
    reg, store = MemoryModelRegistry(), MemoryExampleStore()
    cand = await _candidate(reg)
    after = _registered_at() + timedelta(seconds=1)
    for i in range(200):  # the shadow answers after; the only truth for these ids is from before
        store.items.append(Example(shadow_topic(LIFE, cand), f"r{i}", "billing", "judge", cand, after))
        store.items.append(Example(truth_topic(LIFE), f"r{i}", "billing", "outcome", "", T0))
        store.items.append(Example(truth_topic(LIFE), f"r{i}", "billing", "judge", "", after))  # not truth
    got = await promote(
        registry=reg, ledger=MemoryRunLedger(), store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.9)
    )
    assert (got.applied, got.verdict.blocker) == ("held", "held_out_n")


async def test_a_naive_time_against_an_aware_one_is_undated_not_a_crash() -> None:
    reg, ledger, store = MemoryModelRegistry(), MemoryRunLedger(), MemoryExampleStore()
    cand = await _candidate(reg)
    naive = datetime(2099, 1, 1)  # the point: no time zone
    _held_out(store, cand, 200, 0, at=naive)
    got = await promote(registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.9))
    assert (got.applied, ledger.rows[-1].metrics["undated"]) == ("not_run", 400)
    assert "could not be compared" in got.verdict.reason and ledger.rows[-1].params["look"] is None


class OnceLedger(MemoryRunLedger):
    """Takes the first row, refuses every later one."""

    async def append(self, kind: str, **kw: Any) -> Written:
        if self.rows:
            return Written(0, "unavailable", "full")
        return await super().append(kind, **kw)


async def test_a_failed_alias_move_is_never_on_the_record_as_promoted() -> None:
    reg, store, tally, ledger = StuckRegistry(), MemoryExampleStore(), Tally(), OnceLedger()
    cand = await _candidate(reg)
    _held_out(store, cand, 200, 0, at=_registered_at() + timedelta(seconds=1))
    got = await promote(
        registry=reg, ledger=ledger, store=store, lifecycle=LIFE, rule="queues", bar=Bar(0.9), tally=tally
    )
    assert (got.verdict.decision, got.applied) == ("pass", "alias_failed")
    assert [r.metrics.get("applied") for r in ledger.rows] == [None]  # the row says what was intended
    assert ledger.rows[0].metrics["intended"] == "promoted"
    assert tally.snapshot()["record_failed"] == 1  # the alias_failed row did not land, and is counted


async def test_stores_that_raise_are_could_not_run_never_a_crash() -> None:
    class RaisingStore:
        async def examples(self, topics: Sequence[str], **_: Any) -> ExamplesRead:
            raise OSError("store gone")

    class RaisingLedger(MemoryRunLedger):
        async def latest(self, kind: str, **_: Any) -> RowRead:
            raise OSError("ledger gone")

    class RaisingRegistry(MemoryModelRegistry):
        async def by_alias(self, name: str, alias: str) -> VersionRead:
            raise OSError("registry gone")

    class RaisingMove(MemoryModelRegistry):
        async def set_alias(self, name: str, alias: str, version: int) -> Written:
            if alias == ACTIVE:
                raise OSError("alias gone")
            return await super().set_alias(name, alias, version)

    good = MemoryExampleStore()
    reg = MemoryModelRegistry()
    cand = await _candidate(reg)
    _held_out(good, cand, 200, 0, at=_registered_at() + timedelta(seconds=1))
    kw: dict[str, Any] = {"lifecycle": LIFE, "rule": "queues", "bar": Bar(0.9)}
    for registry, ledger, store, where in (
        (reg, MemoryRunLedger(), RaisingStore(), "store gone"),
        (reg, RaisingLedger(), good, "ledger gone"),
        (RaisingRegistry(), MemoryRunLedger(), good, "registry gone"),
    ):
        got = await promote(registry=registry, ledger=ledger, store=store, **kw)
        assert got.applied == "not_run" and where in got.verdict.reason
    moving = RaisingMove()
    cand = await _candidate(moving)
    store = MemoryExampleStore()
    _held_out(store, cand, 200, 0, at=_registered_at() + timedelta(seconds=1))
    got = await promote(registry=moving, ledger=MemoryRunLedger(), store=store, **kw)
    assert got.applied == "alias_failed"
