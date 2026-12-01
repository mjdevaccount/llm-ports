"""SpendBook / judge_spend: a USD cap's named verdict against the usage ledger."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable

import pytest

from llm_ports.market import (
    NO_CALLS,
    TRAFFIC_EVIDENCE,
    UNKNOWN,
    Gate,
    Spend,
    SpendBook,
    judge_spend,
)
from llm_ports.ports import NameUsage
from tests.market._events import Events


def _u(name: str | None, cost: float, n_unpriced: int = 0) -> NameUsage:
    return NameUsage(name, 3, 0, 10, cost, n_unpriced, 0, None, None)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class Ledger:
    """A scripted `by_name` read: each call pops the next answer (the last one repeats)."""

    def __init__(self, *answers: Iterable[NameUsage] | Exception | None) -> None:
        self.answers = list(answers)
        self.calls = 0

    async def __call__(self) -> Iterable[NameUsage] | None:
        self.calls += 1
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, Exception):
            raise a
        return a


# ── judge_spend ──────────────────────────────────────────────────────────────────────────────


def test_under_with_every_call_priced_admits() -> None:
    v = judge_spend("a", 2.0, Spend(1.5, 0))
    assert (v.outcome, v.refused, v.reason) == ("under", False, None)


def test_under_with_unpriced_calls_is_a_lower_bound_and_admits() -> None:
    v = judge_spend("a", 2.0, Spend(0.0, 4))
    assert (v.outcome, v.refused) == ("under_lower_bound", False)


@pytest.mark.parametrize("cost", [2.0, 2.5])
def test_at_or_over_the_cap_refuses_even_as_a_lower_bound(cost: float) -> None:
    v = judge_spend("a", 2.0, Spend(cost, 7), window="daily")
    assert v.outcome == "over" and v.refused
    assert v.reason == "category_capped: a hit its daily USD cap ($2.00)"


def test_a_zero_cap_refuses_a_zero_spend() -> None:
    assert judge_spend("a", 0.0, NO_CALLS).outcome == "over"


@pytest.mark.parametrize("cost", [None, float("nan"), float("inf")])
def test_unknown_or_non_finite_spend_refuses(cost: float | None) -> None:
    v = judge_spend("a", 2.0, Spend(cost, 0))
    assert v.outcome == "unknown" and v.refused
    assert v.reason == "category_capped: a has a USD cap and its spend is unknown"


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1.0])
def test_a_cap_that_is_not_a_finite_amount_refuses(cap: float) -> None:
    v = judge_spend("a", cap, Spend(0.0, 0), window="daily")
    assert v.outcome == "unknown"
    assert v.reason == "category_capped: a has a daily USD cap and the cap is not a finite amount"


def test_gate_carries_an_optional_usd_cap() -> None:
    assert Gate().usd_cap is None
    assert Gate(usd_cap=1.5).usd_cap == 1.5


# ── SpendBook ────────────────────────────────────────────────────────────────────────────────


async def test_reads_once_per_ttl_and_sums_a_name_across_rows() -> None:
    clock, ledger = Clock(), Ledger([_u("a", 1.0), _u("a", 0.5, 2), _u(None, 9.0), _u("b", 0.1)])
    book = SpendBook(ledger, ttl_s=300, clock=clock)
    assert await book.spend("a", admitted=0) == Spend(1.5, 2)
    assert await book.spend("b", admitted=0) == Spend(0.1, 0)
    clock.t += 299
    assert await book.spend("zzz", admitted=0) == NO_CALLS  # readable, no calls, too little traffic to doubt it
    assert ledger.calls == 1
    clock.t += 1
    await book.spend("a", admitted=0)
    assert ledger.calls == 2


@pytest.mark.parametrize("answer", [None, RuntimeError("down")])
async def test_an_unreadable_read_is_unknown_and_remembered_for_the_dark_ttl(answer: object) -> None:
    clock, events = Clock(), Events()
    ledger = Ledger(answer, [_u("a", 1.0)])  # type: ignore[arg-type]  # scripted None / raise
    book = SpendBook(ledger, dark_ttl_s=30, clock=clock, on_event=events)
    assert await book.spend("a", admitted=0) == UNKNOWN
    clock.t += 29
    assert await book.spend("a", admitted=0) == UNKNOWN
    assert ledger.calls == 1  # no read per call while dark
    clock.t += 1
    assert await book.spend("a", admitted=0) == Spend(1.0, 0)
    assert [e for _, e, _ in events.seen] == ["market_spend_unreadable"]
    assert events.seen[0][0] == logging.WARNING


async def test_empty_while_traffic_rereads_once_then_reads_dark() -> None:
    clock, events = Clock(), Events()
    ledger = Ledger([_u("b", 0.1)])
    book = SpendBook(ledger, refetch_s=60, clock=clock, on_event=events)
    assert await book.spend("a", admitted=TRAFFIC_EVIDENCE - 1) == NO_CALLS
    assert ledger.calls == 1
    assert await book.spend("a", admitted=TRAFFIC_EVIDENCE) == UNKNOWN
    assert ledger.calls == 2  # one refetch, in case the cached read predated the calls
    assert await book.spend("a", admitted=TRAFFIC_EVIDENCE) == UNKNOWN
    assert ledger.calls == 2  # at most one refetch per name per refetch_s
    clock.t += 60
    await book.spend("a", admitted=TRAFFIC_EVIDENCE)
    assert ledger.calls == 3
    assert next(f for _, e, f in events.seen if e == "market_spend_dark") == {"name": "a", "admitted": 5}


async def test_empty_while_traffic_that_the_refetch_finds_is_read() -> None:
    ledger = Ledger([_u("b", 0.1)], [_u("a", 0.7)])
    book = SpendBook(ledger, clock=Clock())
    await book.spend("b", admitted=0)
    assert await book.spend("a", admitted=50) == Spend(0.7, 0)


async def test_a_refetch_that_fails_is_unknown() -> None:
    ledger = Ledger([_u("b", 0.1)], None)
    book = SpendBook(ledger, clock=Clock())
    await book.spend("b", admitted=0)
    assert await book.spend("a", admitted=50) == UNKNOWN


async def test_judge_refuses_unknown_and_says_so() -> None:
    events = Events()
    book = SpendBook(Ledger(None), window="daily", clock=Clock(), on_event=events)
    v = await book.judge("a", 2.0, admitted=1)
    assert v.outcome == "unknown" and v.spend == UNKNOWN
    assert v.reason == "category_capped: a has a daily USD cap and its spend is unknown"
    assert ("market_spend_unknown_refused", {"name": "a", "cap": 2.0}) in [(e, f) for _, e, f in events.seen]


async def test_judge_over_and_under() -> None:
    book = SpendBook(Ledger([_u("a", 3.0), _u("b", 1.0, 1)]), window="daily", clock=Clock())
    assert (await book.judge("a", 2.0, admitted=0)).outcome == "over"
    assert (await book.judge("b", 2.0, admitted=0)).outcome == "under_lower_bound"
    assert (await book.judge("c", 2.0, admitted=0)).outcome == "under"


async def test_a_raising_clock_or_hook_is_unknown_never_a_raise() -> None:
    def bad_clock() -> float:
        raise RuntimeError("clock")

    def bad_hook(_level: int, _event: str, _fields: object) -> None:
        raise RuntimeError("hook")

    assert await SpendBook(Ledger([_u("a", 1.0)]), clock=bad_clock).spend("a", admitted=0) == UNKNOWN
    v = await SpendBook(Ledger(None), clock=Clock(), on_event=bad_hook).judge("a", 1.0, admitted=0)  # type: ignore[arg-type]  # a hook that raises
    assert v.outcome == "unknown"


async def test_forget_drops_every_cached_read() -> None:
    clock = Clock()
    ledger = Ledger(None, [_u("a", 1.0)])
    book = SpendBook(ledger, clock=clock)
    assert await book.spend("a", admitted=0) == UNKNOWN
    book.forget()
    assert await book.spend("a", admitted=0) == Spend(1.0, 0)
    assert ledger.calls == 2


# ── review fixes: single flight, caller errors, bad rows ─────────────────────────────────────


async def test_concurrent_callers_share_one_read() -> None:
    calls = 0

    async def slow() -> list[NameUsage]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return [_u("a", 5.0)]

    book = SpendBook(slow, clock=Clock())
    got = await asyncio.gather(*(book.judge("a", 2.0, admitted=0) for _ in range(20)))
    assert calls == 1
    assert {v.outcome for v in got} == {"over"}


async def test_a_dark_ledger_under_concurrency_is_read_once() -> None:
    ledger = Ledger(None)
    book = SpendBook(ledger, clock=Clock())
    got = await asyncio.gather(*(book.spend("a", admitted=0) for _ in range(10)))
    assert ledger.calls == 1
    assert set(got) == {UNKNOWN}


async def test_forget_during_a_read_never_caches_the_old_ledger() -> None:
    gate = asyncio.Event()
    values = [0.5, 5.0]

    async def read() -> list[NameUsage]:
        v = values.pop(0)
        if v == 0.5:
            await gate.wait()
        return [_u("a", v)]

    book = SpendBook(read, clock=Clock())
    first = asyncio.create_task(book.judge("a", 2.0, admitted=0))
    await asyncio.sleep(0)
    book.forget()
    gate.set()
    assert (await first).outcome == "unknown"  # its read was dropped: unknown, never the old 0.5
    assert (await book.judge("a", 2.0, admitted=0)).outcome == "over"  # a fresh read of the new ledger


async def test_a_clock_that_raises_after_the_read_is_unknown_and_caches_nothing() -> None:
    ticks = iter([1.0])

    def clock() -> float:
        return next(ticks)  # the second call raises StopIteration's RuntimeError path below

    events = Events()
    book = SpendBook(Ledger([_u("a", 1.0)]), clock=clock, on_event=events)
    assert await book.spend("a", admitted=0) == UNKNOWN
    assert "market_spend_unreadable" in [e for _, e, _ in events.seen]


@pytest.mark.parametrize("cap", [None, True, "2"])
async def test_a_cap_that_is_not_a_number_refuses_never_raises(cap: object) -> None:
    v = judge_spend("a", cap, NO_CALLS)  # type: ignore[arg-type]  # a caller error, refused not raised
    assert v.outcome == "unknown"
    assert v.refused
    w = await SpendBook(Ledger([]), clock=Clock()).judge("a", cap, admitted=0)  # type: ignore[arg-type]  # as above
    assert w.outcome == "unknown"


@pytest.mark.parametrize("admitted", [None, -1, True, 1.5])
async def test_an_admitted_count_that_is_not_a_count_is_unknown(admitted: object) -> None:
    ledger = Ledger([_u("a", 0.1)])
    got = await SpendBook(ledger, clock=Clock()).spend("a", admitted=admitted)  # type: ignore[arg-type]  # a caller error
    assert got == UNKNOWN
    assert ledger.calls == 0  # the ledger is not blamed for it


@pytest.mark.parametrize(("cost", "unpriced"), [(-4.0, 0), (float("nan"), 0), (float("inf"), 0), (1.0, -1)])
async def test_a_negative_or_non_finite_row_makes_the_read_unreadable(cost: float, unpriced: int) -> None:
    events = Events()
    book = SpendBook(Ledger([_u("a", 5.0), _u("a", cost, unpriced)]), clock=Clock(), on_event=events)
    assert await book.spend("a", admitted=0) == UNKNOWN
    assert [e for _, e, _ in events.seen] == ["market_spend_unreadable"]
