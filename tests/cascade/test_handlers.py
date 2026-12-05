"""handlers: the registry, rules as data, stored answers, and rules loaded from a registry."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from llm_ports.cascade import Answer, Coded, CouldNotLook, Handlers, StoredAnswers, TableRule, load_rule, resolve
from llm_ports.cascade.handlers import look
from llm_ports.learn import Example, ExamplesRead, Source
from llm_ports.learn.registry import MemoryModelRegistry
from llm_ports.learn.stores import MemoryExampleStore
from tests.cascade._fixtures import Model, Ticket, lifecycle, ok, password_rule, rung, ticket_kind

T0 = datetime(2026, 1, 1, tzinfo=UTC)


class DarkStore:
    """An example store that cannot be read."""

    async def examples(
        self, topics: Sequence[str], *, since: datetime | None = None, source: Source | None = None
    ) -> ExamplesRead:
        return ExamplesRead((), "unavailable", "connection refused")


def test_a_registry_orders_states_and_refuses_duplicates() -> None:
    a = Coded("a", password_rule, 0.9)
    b = Coded("b", password_rule, 0.9, state="shadow")
    reg = Handlers([a]).add(b)
    assert [h.name for h in reg.active] == ["a"] and [h.name for h in reg.shadow] == ["b"]
    moved = reg.with_state("b", "active")
    assert [h.name for h in moved.active] == ["a", "b"] and moved.shadow == ()
    with pytest.raises(KeyError):
        reg.with_state("c", "active")
    with pytest.raises(ValueError, match="duplicate"):
        Handlers([a, a])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "", "declared": 0.9}, "needs a name"),
        ({"name": "x", "declared": 0.0}, "declared"),
        ({"name": "x", "declared": 1.2}, "declared"),
        ({"name": "x", "declared": 0.9, "state": "live"}, "state"),
    ],
)
def test_a_coded_declaration_is_checked(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Coded(answer=password_rule, **kwargs)  # type: ignore[arg-type]  # the planted defect


async def test_a_table_rule_answers_its_keys_only() -> None:
    rule = TableRule(ticket_kind, {"billing": {"value": "billing", "confidence": 0.97, "n": 40}, "bad": {"n": 1}})
    assert rule(Ticket("a", "x", kind="billing")) == Answer("billing", 0.97, "rule billing")
    assert rule(Ticket("a", "x", kind="other")) is None
    assert rule(Ticket("a", "x", kind="")) is None
    assert isinstance(rule(Ticket("a", "x", kind="bad")), CouldNotLook)
    bare = TableRule(ticket_kind, {"billing": {"value": "billing"}})
    assert bare(Ticket("a", "x", kind="billing")) == Answer("billing", None, "rule billing")


async def test_stored_answers_answer_agreeing_trusted_labels() -> None:
    store = MemoryExampleStore(
        [
            Example("q", "r1", "billing", "outcome", at=T0, ref={"key": "billing"}),
            Example("q", "r2", "billing", "human", at=T0, ref={"key": "billing"}),
            Example("q", "r3", "access", "outcome", ref={"key": "access"}),
            Example("q", "r4", "security", "human", ref={"key": "access"}),
            Example("q", "r5", "spam", "model", ref={"key": "spam"}),
        ]
    )
    cache = StoredAnswers(store, "q", ticket_kind)
    got = await cache(Ticket("a", "x", kind="billing"))
    assert isinstance(got, Answer) and got.value == "billing" and "2 stored human/outcome" in got.reason
    assert await cache(Ticket("a", "x", kind="access")) is None  # disagreement is not an answer
    assert await cache(Ticket("a", "x", kind="spam")) is None  # a model's own answer is not trusted
    assert await cache(Ticket("a", "x", kind="")) is None


async def test_an_unreadable_store_is_could_not_look_never_confident() -> None:
    cache = StoredAnswers(DarkStore(), "q", ticket_kind)
    got = await cache(Ticket("a", "x", kind="billing"))
    assert got == CouldNotLook("store: connection refused")
    model = Model(ok("billing"))
    life = lifecycle(Coded("cache", cache, 1.0), rungs=(rung("small", model),))
    res = await resolve(life, Ticket("a", "x", kind="billing"))
    assert res.route == "model" and res.steps[0].status == "could_not_look" and model.calls == 1


async def test_load_rule_from_a_registry() -> None:
    reg = MemoryModelRegistry()
    none = await load_rule(reg, "queues", alias="active", key=ticket_kind, declared=0.95)
    assert none.name == "queues@active" and await look(none, Ticket("a", "x")) is None
    await reg.register("queues", model={"rules": {"billing": {"value": "billing"}}})
    await reg.set_alias("queues", "active", 1)
    rule = await load_rule(reg, "queues", alias="active", key=ticket_kind, declared=0.95)
    assert rule.name == "queues@1"
    assert await look(rule, Ticket("a", "x", kind="billing")) == Answer("billing", None, "rule billing")
    await reg.register("queues", model={"weights": [1, 2]})
    await reg.set_alias("queues", "shadow", 2)
    broken = await load_rule(reg, "queues", alias="shadow", key=ticket_kind, declared=0.95, state="shadow")
    assert broken.state == "shadow" and isinstance(await look(broken, Ticket("a", "x")), CouldNotLook)


async def test_an_unreadable_registry_gives_a_handler_that_cannot_look(tmp_path: object) -> None:
    from pathlib import Path

    from llm_ports.learn.registry import JsonlModelRegistry

    path = Path(str(tmp_path)) / "dir-not-file"
    path.mkdir()
    reg = JsonlModelRegistry(path)
    handler = await load_rule(reg, "queues", alias="active", key=ticket_kind, declared=0.95)
    got = await look(handler, Ticket("a", "x", kind="billing"))
    assert isinstance(got, CouldNotLook) and got.reason.startswith("registry:")


async def test_stored_answers_match_the_recorded_key_never_the_request_id() -> None:
    store = MemoryExampleStore(
        [
            # what a Cascade records: the request id as subject, the feature key in ref
            Example("q", "t1", "billing", "outcome", at=T0, ref={"key": "billing"}),
            Example("q", "t2", "billing", "outcome", at=T0, ref={"key": "billing"}),
            # a request whose key could not be computed: its id must never be read as a key
            Example("q", "access", "spam", "outcome", at=T0),
        ]
    )
    cache = StoredAnswers(store, "q", ticket_kind)
    got = await cache(Ticket("a", "x", kind="billing"))
    assert isinstance(got, Answer) and got.value == "billing" and got.reason.startswith("2 stored")
    assert await cache(Ticket("a", "x", kind="t1")) is None
    assert await cache(Ticket("a", "x", kind="access")) is None


async def test_a_registry_that_raises_gives_a_handler_that_cannot_look() -> None:
    class Raising(MemoryModelRegistry):
        async def by_alias(self, name: str, alias: str) -> object:  # type: ignore[override]  # the point: it raises
            raise OSError("disk gone")

    handler = await load_rule(Raising(), "queues", alias="active", key=ticket_kind, declared=0.95)
    got = await look(handler, Ticket("a", "x", kind="billing"))
    assert isinstance(got, CouldNotLook) and "raised OSError" in got.reason
