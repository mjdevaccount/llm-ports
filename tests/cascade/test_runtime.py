"""runtime: every decision is counted, emitted and landed as data; a dead sink is counted too."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from llm_ports.cascade import Answer, Cascade, Coded
from llm_ports.cascade.runtime import (
    COULD_NOT_LOOK,
    DECIDED,
    DECISION_KIND,
    RECORD_FAILED,
    RUNG_UNAVAILABLE,
    answers_topic,
    default_label,
    shadow_topic,
    truth_topic,
)
from llm_ports.learn import Example, ExamplesRead, Source, Written
from llm_ports.learn.stores import MemoryExampleStore, MemoryRunLedger
from llm_ports.ports import Generated
from tests.cascade._fixtures import Model, Ticket, lifecycle, ok, password_rule, rung

T0 = datetime(2026, 1, 1, tzinfo=UTC)
RESET = Ticket("t1", "I forgot my password", kind="access")
OTHER = Ticket("t2", "the invoice total looks wrong", kind="billing")


def _now() -> datetime:
    return T0


class Events:
    def __init__(self) -> None:
        self.seen: list[tuple[int, str, dict[str, Any]]] = []

    def __call__(self, level: int, event: str, fields: Mapping[str, Any]) -> None:
        self.seen.append((level, event, dict(fields)))

    def names(self) -> list[str]:
        return [e for _, e, _ in self.seen]


class DeadStore:
    async def examples(
        self, topics: Sequence[str], *, since: datetime | None = None, source: Source | None = None
    ) -> ExamplesRead:
        return ExamplesRead((), "unavailable", "down")

    async def put(self, examples: Sequence[Example]) -> Written:
        return Written(0, "unavailable", "down")


class RaisingLedger:
    async def append(
        self, kind: str, *, subject: str, params: Mapping[str, Any], metrics: Mapping[str, Any]
    ) -> Written:
        raise RuntimeError("broke its contract")

    async def latest(self, *a: Any, **k: Any) -> Any:  # pragma: no cover - not read here
        raise NotImplementedError


def _life() -> Any:
    shadow = Coded("candidate", lambda t: Answer("billing" if t.kind == "billing" else "other"), 0.9, state="shadow")
    return lifecycle(Coded("password", password_rule, 0.99), shadow, rungs=(rung("small", Model(ok("billing"))),))


async def test_every_decision_lands_as_a_ledger_row_and_labels() -> None:
    ledger, store, events = MemoryRunLedger(now=_now), MemoryExampleStore(), Events()
    cascade = Cascade(_life(), ledger=ledger, examples=store, on_event=events, now=_now)
    coded = await cascade.run(RESET)
    modelled = await cascade.run(OTHER)
    assert (coded.route, coded.recorded, modelled.route, modelled.recorded) == ("coded", "ok", "model", "ok")
    assert [r.kind for r in ledger.rows] == [DECISION_KIND, DECISION_KIND]
    row = ledger.rows[1]
    assert row.subject == "tickets" and row.params == {"request_id": "t2", "key": "billing"}
    assert row.metrics["route"] == "model" and row.metrics["label"] == "billing"
    topics = sorted((e.topic, e.subject, e.value, e.source, e.by) for e in store.items)
    assert topics == [
        (answers_topic("tickets"), "t2", "billing", "model", "small"),
        (shadow_topic("tickets", "candidate"), "t1", "other", "judge", "candidate"),
        (shadow_topic("tickets", "candidate"), "t2", "billing", "judge", "candidate"),
    ]
    assert all(e.ref == {"key": e.ref["key"]} and e.at == T0 for e in store.items)
    snap = cascade.tally.snapshot()
    assert (snap["coded"], snap["model"], snap["model_calls"], snap["shadow_answered"]) == (1, 1, 1, 2)
    assert (snap["shadow_agreed"], snap["shadow_disagreed"]) == (1, 1)
    assert events.names() == [DECIDED, DECIDED] and events.seen[0][0] == logging.DEBUG


async def test_no_sinks_records_nothing_and_says_off() -> None:
    res = await Cascade(_life()).run(RESET)
    assert res.recorded == "off"


async def test_a_dead_sink_is_counted_and_emitted_never_raised() -> None:
    events = Events()
    cascade = Cascade(_life(), ledger=RaisingLedger(), examples=DeadStore(), on_event=events)
    res = await cascade.run(OTHER)
    assert (res.route, res.recorded) == ("model", "failed")
    assert cascade.tally.snapshot()["record_failed"] == 2
    failed = [f for _, e, f in events.seen if e == RECORD_FAILED]
    assert [f["where"].split(":")[0] for f in failed] == ["ledger", "examples"]
    assert "RuntimeError" in failed[0]["where"]


async def test_a_failed_look_is_counted_and_emitted() -> None:
    events = Events()
    dark = Coded("dark", lambda _t: (_ for _ in ()).throw(OSError("gone")), 1.0)  # type: ignore[arg-type,return-value]  # raises when called
    cascade = Cascade(lifecycle(dark), on_event=events)
    res = await cascade.run(RESET)
    assert res.route == "abstain" and cascade.tally.snapshot()["could_not_look"] == 1
    assert [e for _, e, _ in events.seen if e == COULD_NOT_LOOK] == [COULD_NOT_LOOK]


async def test_outcomes_land_under_the_truth_topic() -> None:
    store = MemoryExampleStore()
    cascade = Cascade(_life(), examples=store, now=_now)
    assert (await cascade.outcome(OTHER, "billing")).ok
    assert (await cascade.outcome(RESET, "access", source="human", by="reviewer")).ok
    got = [(e.topic, e.subject, e.value, e.source, e.ref) for e in store.items]
    assert got == [
        (truth_topic("tickets"), "t2", "billing", "outcome", {"key": "billing"}),
        (truth_topic("tickets"), "t1", "access", "human", {"key": "access"}),
    ]


async def test_an_outcome_that_cannot_land_says_why() -> None:
    assert (await Cascade(_life()).outcome(OTHER, "billing")).outcome == "request_fault"
    assert (await Cascade(_life(), examples=MemoryExampleStore()).outcome(OTHER, None)).outcome == "request_fault"
    events = Events()
    dead = Cascade(_life(), examples=DeadStore(), on_event=events)
    got = await dead.outcome(OTHER, "billing")
    assert got.outcome == "unavailable" and dead.tally.snapshot()["record_failed"] == 1
    assert events.names() == [RECORD_FAILED]

    def no_id(_t: Ticket) -> str:
        raise KeyError("id")

    from dataclasses import replace

    blind = Cascade(replace(_life(), request_id=no_id), examples=MemoryExampleStore())
    assert (await blind.outcome(OTHER, "billing")).outcome == "request_fault"


async def test_a_key_or_label_that_raises_is_left_out_and_counted_as_a_failed_record() -> None:
    from dataclasses import replace

    def bad_key(_t: Ticket) -> str | None:
        raise ValueError("no key")

    def bad_label(_v: object) -> str:
        raise ValueError("no label")

    store, ledger, events = MemoryExampleStore(), MemoryRunLedger(now=_now), Events()
    cascade = Cascade(replace(_life(), key=bad_key), ledger=ledger, examples=store, label=bad_label, on_event=events)
    res = await cascade.run(OTHER)
    assert res.recorded == "failed" and store.items == []
    assert ledger.rows[0].params["key"] is None and ledger.rows[0].metrics["label"] is None
    failed = sorted(f["where"].split(":")[0] for _, e, f in events.seen if e == RECORD_FAILED)
    assert failed == ["key", "label", "shadow candidate label"]
    assert cascade.tally.snapshot()["record_failed"] == 3
    nokey = Cascade(replace(_life(), key=None), examples=MemoryExampleStore())
    assert (await nokey.run(OTHER)).recorded == "ok"
    assert (await cascade.outcome(OTHER, "billing")).reason.startswith("label: ValueError")
    events = Events()
    keyless = Cascade(replace(_life(), key=bad_key), examples=MemoryExampleStore(), on_event=events)
    got = await keyless.outcome(OTHER, "billing")
    assert (got.outcome, got.reason.split(":")[0]) == ("request_fault", "key")
    assert keyless.tally.snapshot()["record_failed"] == 1 and events.names() == [RECORD_FAILED]


async def test_an_empty_key_is_still_a_key() -> None:
    from dataclasses import replace

    store = MemoryExampleStore()
    cascade = Cascade(replace(_life(), key=lambda _t: ""), examples=store, now=_now)
    assert (await cascade.outcome(OTHER, "billing")).ok and store.items[0].ref == {"key": ""}


async def test_a_rung_that_cannot_be_served_is_emitted_and_counted() -> None:
    events = Events()
    down = rung("small", Model(Generated(value=None, outcome="unavailable")))
    cascade = Cascade(lifecycle(rungs=(down,)), on_event=events)
    res = await cascade.run(OTHER)
    assert res.route == "abstain" and cascade.tally.snapshot()["unavailable"] == 1
    assert [f["rung"] for _, e, f in events.seen if e == RUNG_UNAVAILABLE] == ["small"]


def test_default_label() -> None:
    assert default_label("a") == "a" and default_label(2) == 2 and default_label(0.5) == 0.5
    assert default_label(None) is None
    assert default_label({"b": 1, "a": [True]}) == '{"a": [true], "b": 1}'
    assert default_label(True) == "true"
    circular: list[Any] = []
    circular.append(circular)
    assert default_label(circular) is None
