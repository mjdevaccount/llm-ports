"""ladder: checks, coded handlers, model rungs and abstain, in both directions."""

from __future__ import annotations

import math

import pytest

from llm_ports.cascade import Answer, Coded, CouldNotLook, Handlers, Lifecycle, Rung, resolve
from llm_ports.ports import Generated, failure
from tests.cascade._fixtures import Model, Ticket, lifecycle, ok, password_rule, rung, ticket_id

RESET = Ticket("t1", "I forgot my password")
OTHER = Ticket("t2", "the invoice total looks wrong", kind="billing")


async def test_a_confident_coded_handler_answers_with_zero_model_calls() -> None:
    model = Model(ok("billing"))
    life = lifecycle(Coded("password", password_rule, 0.99), rungs=(rung("small", model),))
    res = await resolve(life, RESET)
    assert (res.route, res.value, res.by, res.model_calls) == ("coded", "access", "password", 0)
    assert res.confidence == 0.99 and res.answered
    assert model.calls == 0


async def test_a_handler_below_the_bar_escalates_to_the_model() -> None:
    model = Model(ok("access"))
    life = lifecycle(Coded("password", password_rule, 0.80), rungs=(rung("small", model),))
    res = await resolve(life, RESET)
    assert (res.route, res.value, res.by, res.model_calls) == ("model", "access", "small", 1)
    assert [s.status for s in res.steps] == ["below_bar", "accepted"]


async def test_a_low_confidence_reply_escalates_to_the_next_rung() -> None:
    small, large = Model(ok("billing"), score=0.6), Model(ok("billing"), score=0.97)
    life = lifecycle(rungs=(rung("small", small), rung("large", large)))
    res = await resolve(life, OTHER)
    assert (res.route, res.by, res.model_calls, res.confidence) == ("model", "large", 2, 0.97)
    assert [(s.name, s.status) for s in res.steps] == [("small", "below_bar"), ("large", "accepted")]


async def test_abstain_when_nothing_clears_the_bar() -> None:
    small, large = Model(ok("billing"), score=0.5), Model(ok("billing"), score=0.7)
    life = lifecycle(Coded("password", password_rule, 0.99), rungs=(rung("small", small), rung("large", large)))
    res = await resolve(life, OTHER)
    assert (res.route, res.value, res.by, res.confidence, res.model_calls) == ("abstain", None, "", None, 2)
    assert not res.answered
    assert "large below_bar" in res.reason


async def test_abstain_with_nothing_to_ask() -> None:
    res = await resolve(lifecycle(), OTHER)
    assert (res.route, res.reason) == ("abstain", "no handler or rung to ask")


async def test_an_unknown_confidence_never_clears_a_bar() -> None:
    for score in (None, math.nan):
        res = await resolve(lifecycle(rungs=(rung("small", Model(ok("x"), score=score)),)), OTHER)
        assert res.route == "abstain"


async def test_a_handler_that_cannot_look_is_never_confident() -> None:
    def broken(_t: Ticket) -> Answer[str] | None:
        raise OSError("rules file unreadable")

    async def dark(_t: Ticket) -> CouldNotLook:
        return CouldNotLook("store down")

    model = Model(ok("access"))
    life = lifecycle(Coded("broken", broken, 1.0), Coded("dark", dark, 1.0), rungs=(rung("small", model),))
    res = await resolve(life, RESET)
    assert res.route == "model" and model.calls == 1
    assert [(s.name, s.status) for s in res.steps[:2]] == [("broken", "could_not_look"), ("dark", "could_not_look")]
    assert res.steps[0].reason.startswith("OSError: rules file unreadable")


async def test_a_handler_returning_a_stranger_cannot_look() -> None:
    life = lifecycle(Coded("odd", lambda _t: "access", 1.0))  # type: ignore[arg-type,return-value]  # the planted defect
    res = await resolve(life, RESET)
    assert res.steps[0].status == "could_not_look" and "returned str" in res.steps[0].reason


async def test_an_answer_confidence_below_declared_is_read_and_a_nan_is_unknown() -> None:
    life = lifecycle(Coded("low", lambda _t: Answer("access", 0.5), 0.99))
    assert (await resolve(life, RESET)).steps[0].status == "below_bar"
    life = lifecycle(Coded("nan", lambda _t: Answer("access", math.nan), 0.99))
    step = (await resolve(life, RESET)).steps[0]
    assert (step.status, step.confidence) == ("below_bar", None)
    life = lifecycle(Coded("high", lambda _t: Answer("access", 1.0), 0.97))
    assert (await resolve(life, RESET)).confidence == 0.97


async def test_input_checks_refuse_before_anything_runs() -> None:
    model = Model(ok("x"))

    def not_empty(t: Ticket) -> str | None:
        return "empty text" if not t.text else None

    def crashes(_t: Ticket) -> str | None:
        raise ValueError("bad")

    life = lifecycle(Coded("password", password_rule, 0.99), rungs=(rung("small", model),), checks=(not_empty,))
    res = await resolve(life, Ticket("t3", ""))
    assert (res.route, res.reason, res.model_calls, model.calls) == ("invalid", "not_empty: empty text", 0, 0)
    life = lifecycle(rungs=(rung("small", model),), checks=(crashes,))
    res = await resolve(life, RESET)
    assert res.route == "invalid" and "check raised: ValueError" in res.reason
    assert res.steps[0].status == "could_not_look"  # a crashed check did not look; it did not fail the request
    life = lifecycle(Coded("password", password_rule, 0.99), checks=(not_empty,))
    assert (await resolve(life, RESET)).steps[0].status == "passed"


async def test_a_request_without_an_id_is_invalid() -> None:
    def no_id(_t: Ticket) -> str:
        raise KeyError("id")

    res = await resolve(Lifecycle("tickets", no_id), RESET)
    assert (res.route, res.request_id, res.steps[0].status) == ("invalid", "", "could_not_look")


async def test_shadow_handlers_run_on_every_request_and_never_answer() -> None:
    model = Model(ok("access"))
    shadow = Coded("candidate", lambda _t: Answer("security"), 0.99, state="shadow")
    declines = Coded("quiet", lambda _t: None, 0.99, state="shadow")
    dark = Coded("dark", lambda _t: CouldNotLook("down"), 0.99, state="shadow")
    life = lifecycle(Coded("password", password_rule, 0.99), shadow, declines, dark, rungs=(rung("small", model),))
    coded = await resolve(life, RESET)
    assert (coded.route, coded.value, dict(coded.shadow)) == ("coded", "access", {"candidate": "security"})
    modelled = await resolve(life, OTHER)
    assert (modelled.route, dict(modelled.shadow)) == ("model", {"candidate": "security"})
    assert [s.status for s in modelled.steps if s.stage == "shadow"] == ["answered", "declined", "could_not_look"]


async def test_rungs_that_cannot_serve_or_refuse_escalate() -> None:
    gated = Model(Generated(value=None, outcome="gated", failure=failure("gated", reason="lane off")))
    bad = Model(Generated(value=None, outcome="invalid", failure=failure("invalid_output", reason="gate: x")))

    async def raises(_t: Ticket) -> Generated[str]:
        raise ConnectionError("refused")

    async def stranger(_t: Ticket) -> Generated[str]:
        return "billing"  # type: ignore[return-value]  # the point: a rung that broke its contract

    final = Model(ok("billing"))
    life = lifecycle(
        rungs=(
            rung("gated", gated),
            rung("bad", bad),
            Rung("raises", raises, final.confidence, 0.9),
            Rung("stranger", stranger, final.confidence, 0.9),
            rung("final", final),
        )
    )
    res = await resolve(life, OTHER)
    assert res.by == "final" and res.model_calls == 5
    assert [s.status for s in res.steps] == ["unavailable", "rejected", "unavailable", "unavailable", "accepted"]
    assert "not a Generated" in res.steps[3].reason


async def test_reply_checks_and_admission_rules() -> None:
    def known_queue(_t: Ticket, value: str) -> str | None:
        return None if value in {"access", "billing"} else f"unknown queue {value}"

    def crashes(_t: Ticket, _v: str) -> str | None:
        raise RuntimeError("x")

    def short_only(t: Ticket) -> bool:
        return len(t.text) < 10

    def admit_crash(_t: Ticket) -> bool:
        raise RuntimeError("x")

    small = Model(ok("spam"))
    mid = Model(ok("billing"))
    skipped, crashed = Model(ok("billing")), Model(ok("billing"))
    life = lifecycle(
        rungs=(
            rung("tiny", skipped, admits=short_only),
            rung("crash", crashed, admits=admit_crash),
            rung("small", small, checks=(known_queue,)),
            rung("mid-crash", mid, checks=(crashes,)),
            rung("mid", mid, checks=(known_queue,)),
        )
    )
    res = await resolve(life, OTHER)
    assert [s.status for s in res.steps] == ["skipped", "skipped", "rejected", "rejected", "accepted"]
    assert res.model_calls == 3 and skipped.calls == 0 and crashed.calls == 0
    assert "unknown queue spam" in res.steps[2].reason


async def test_a_confidence_function_that_raises_is_below_the_bar() -> None:
    def boom(_t: Ticket, _r: Generated[str]) -> float | None:
        raise ZeroDivisionError

    life = lifecycle(rungs=(Rung("small", Model(ok("x")), boom, 0.5),))
    res = await resolve(life, OTHER)
    assert res.route == "abstain" and "confidence raised" in res.steps[0].reason


def test_declarations_are_checked_at_construction() -> None:
    with pytest.raises(ValueError, match="needs a name"):
        Rung("", Model(ok("x")), Model(ok("x")).confidence, 0.5)
    with pytest.raises(ValueError, match="accept_at"):
        Rung("r", Model(ok("x")), Model(ok("x")).confidence, 1.5)
    with pytest.raises(ValueError, match="needs a name"):
        Lifecycle("", ticket_id)
    with pytest.raises(ValueError, match="coded_at"):
        Lifecycle("x", ticket_id, coded_at=0.0)
    with pytest.raises(ValueError, match="duplicate rung"):
        lifecycle(rungs=(rung("a", Model(ok("x"))), rung("a", Model(ok("x")))))
    assert Lifecycle("x", ticket_id).handlers.all == ()
    assert isinstance(Handlers[Ticket, str](), Handlers)
