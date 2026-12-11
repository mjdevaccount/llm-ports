"""Cached control reads: TTL, last-known on a failed read (deferred one TTL), and the gate's verdicts."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from llm_ports import call
from llm_ports.market import CATEGORY_CAPPED, CATEGORY_DISABLED, GATE_UNREAD, Gate, GateCache, LastKnown
from llm_ports.testing import StubGenerator
from tests.conftest import Role
from tests.market._events import Events


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class Store:
    def __init__(self, *values: Any) -> None:
        self.values = list(values)
        self.reads = 0

    async def __call__(self) -> Any:
        self.reads += 1
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


async def test_last_known_reads_once_per_ttl_and_serves_the_last_value_on_a_failure() -> None:
    clock, events = Clock(), Events()
    store = Store(False, RuntimeError("db down"), True)
    flag = LastKnown(store, True, name="work_enabled", ttl_s=10.0, clock=clock, on_event=events)
    assert flag.value is True and not flag.fresh and not flag.known
    assert await flag.get() is False and flag.known
    clock.t += 5
    assert await flag.get() is False and store.reads == 1, "fresh: no read"
    clock.t += 6
    assert await flag.get() is False, "a failed read keeps the last known value"
    assert events.seen == [
        (
            logging.WARNING,
            "market_read_failed",
            {"value": "work_enabled", "reason": "RuntimeError: db down", "serving": "last_known"},
        )
    ]
    clock.t += 5
    assert await flag.get() is False and store.reads == 2, "the failed read is fresh too: no hot retry"
    clock.t += 6
    assert await flag.get() is True and store.reads == 3
    flag.invalidate()
    assert not flag.fresh
    flag.prime(False)
    assert flag.fresh and await flag.get() is False and store.reads == 3


async def test_the_gate_judges_the_cached_rows() -> None:
    clock = Clock()
    rows = {
        "off": Gate(enabled=False),
        "capped": Gate(call_cap=3, used=3),
        "under": Gate(call_cap=3, used=2),
        "unknown_use": Gate(call_cap=3, used=None),
    }
    gates = GateCache(Store(rows), window="daily", clock=clock)
    assert await gates.refresh() == rows
    assert gates.gates == rows
    assert gates.check("off") == f"{CATEGORY_DISABLED}: off is switched off"
    assert gates.check("capped") == f"{CATEGORY_CAPPED}: capped hit its daily call cap (3)"
    assert gates.check("under") is None
    assert gates.check("unknown_use") is None
    assert gates.check("unseeded") is None
    assert gates.check(None) is None and gates.check("") is None
    gates.invalidate()
    gates.prime({"capped": Gate(call_cap=3, used=3)})
    windowless = GateCache(Store(), clock=clock)
    windowless.prime({"c": Gate(call_cap=1, used=1)})
    assert windowless.check("c") == f"{CATEGORY_CAPPED}: c hit its call cap (1)"


async def test_admit_is_a_call_hook_that_gates_before_a_trace_opens() -> None:
    gates = GateCache(Store())
    gates.prime({"demo.off": Gate(enabled=False)})
    role = Role("demo.off", tier="local")
    res = await call.generate(role, prompt="p", generator=StubGenerator(["x"]), hooks=call.Hooks(admit=gates.admit))
    assert (res.outcome, res.reason) == ("gated", "category_disabled: demo.off is switched off")
    ok = Role("demo.on", tier="local")
    res = await call.generate(ok, prompt="p", generator=StubGenerator(["x"]), hooks=call.Hooks(admit=gates.admit))
    assert res.outcome == "ok"


async def test_a_gate_never_read_refuses_and_fail_open_admits_with_an_event() -> None:
    """Spec routing test 10: a never-refreshed gate gates with gate_unread; refreshed and enabled admits."""
    events = Events()
    closed = GateCache(Store(RuntimeError("db down"), {"demo.on": Gate()}), on_event=events, clock=Clock())
    reason = closed.check("demo.on")
    assert reason is not None and reason.startswith(f"{GATE_UNREAD}: ")
    role = Role("demo.on", tier="local")
    res = await call.generate(role, prompt="p", generator=StubGenerator(["x"]), hooks=call.Hooks(admit=closed.admit))
    assert res.outcome == "gated" and (res.reason or "").startswith(GATE_UNREAD)
    await closed.refresh()
    assert closed.check("demo.on") is not None, "a failed first read is still unread"
    closed.invalidate()
    await closed.refresh()
    assert closed.check("demo.on") is None, "refreshed and enabled: admitted"
    res = await call.generate(role, prompt="p", generator=StubGenerator(["x"]), hooks=call.Hooks(admit=closed.admit))
    assert res.outcome == "ok"
    assert closed.check("") is None and closed.check(None) is None

    opened = GateCache(Store(), fail_open=True, on_event=events)
    events.seen.clear()
    assert opened.check("demo.on") is None and opened.check("demo.on") is None
    assert events.seen == [(logging.WARNING, "market_gate_unread", {"category": "demo.on", "serving": "open"})] * 2


async def test_a_fail_closed_refusal_emits_gate_unread_too_until_a_refresh_succeeds() -> None:
    events = Events()
    gates = GateCache(Store(RuntimeError("db down"), {"demo.on": Gate()}), on_event=events, clock=Clock())
    await gates.refresh()  # the boot read fails
    events.seen.clear()
    assert gates.check("demo.on") is not None
    assert events.seen == [(logging.WARNING, "market_gate_unread", {"category": "demo.on", "serving": "closed"})]
    assert gates.check(None) is None and len(events.seen) == 1, "no category is not judged from nothing"
    gates.invalidate()
    await gates.refresh()
    events.seen.clear()
    assert gates.check("demo.on") is None and events.seen == [], "read once: judged from the gates, silently"


async def test_known_follows_the_first_good_read_and_forget_goes_back_to_a_fresh_process() -> None:
    clock = Clock()
    gates = GateCache(Store(RuntimeError("db down"), {"demo.off": Gate(enabled=False)}, {}), clock=clock)
    assert not gates.known
    await gates.refresh()
    assert not gates.known, "a failed read is not a read"
    gates.invalidate()
    await gates.refresh()
    assert gates.known and gates.check("demo.off") is not None
    gates.forget()
    assert not gates.known and gates.gates == {}, "forgotten: no gates, never read"
    reason = gates.check("demo.off")
    assert reason is not None and reason.startswith(f"{GATE_UNREAD}: demo.off "), "unread again: refused, naming it"
    await gates.refresh()  # stale after forget: the next refresh reads, without an invalidate
    assert gates.known and gates.check("demo.off") is None


async def test_last_known_forget_restores_the_initial_value_and_reads_next() -> None:
    store = Store(5)
    value = LastKnown(store, 0, clock=Clock())
    value.prime(3)
    assert value.known and await value.get() == 3 and store.reads == 0
    value.forget()
    assert not value.known and value.value == 0 and not value.fresh
    assert await value.get() == 5 and store.reads == 1


class Slow:
    """A store read that waits until released, counting how many reads started."""

    def __init__(self, value: Any, *, fail: bool = False) -> None:
        self.value, self.fail = value, fail
        self.reads = 0
        self.release = asyncio.Event()

    async def __call__(self) -> Any:
        self.reads += 1
        await self.release.wait()
        if self.fail:
            raise RuntimeError("db down")
        return self.value


async def test_callers_that_find_the_value_stale_together_share_one_read() -> None:
    store = Slow(7)
    value = LastKnown(store, 0, clock=Clock())
    waiters = [asyncio.create_task(value.get()) for _ in range(5)]
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert store.reads == 1
    store.release.set()
    assert await asyncio.gather(*waiters) == [7] * 5 and store.reads == 1


async def test_a_cancelled_caller_does_not_cancel_the_read_for_the_others() -> None:
    store = Slow(7)
    value = LastKnown(store, 0, clock=Clock())
    first, second = asyncio.create_task(value.get()), asyncio.create_task(value.get())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    first.cancel()
    store.release.set()
    assert await second == 7 and store.reads == 1
    assert first.cancelled()


async def test_ensure_waits_for_the_first_read_and_is_free_after() -> None:
    clock = Clock()
    store = Store({"a": Gate(enabled=False)})
    gates = GateCache(store, clock=clock, on_event=Events())
    assert (gates.check("a") or "").startswith(GATE_UNREAD)
    assert await gates.ensure() is True and store.reads == 1
    assert (gates.check("a") or "").startswith(CATEGORY_DISABLED)
    clock.t += 60
    assert await gates.ensure() is True and store.reads == 1, "known: no read, even when stale"


async def test_ensure_is_false_while_the_first_read_fails_and_reads_again_after_the_ttl() -> None:
    clock = Clock()
    store = Store(RuntimeError("db down"), True)
    flag = LastKnown(store, False, ttl_s=10.0, clock=clock, on_event=Events())
    assert await flag.ensure() is False and store.reads == 1
    assert await flag.ensure() is False and store.reads == 1, "the failed read is fresh: no hot retry"
    clock.t += 11
    assert await flag.ensure() is True and store.reads == 2


async def test_kick_starts_one_background_read_and_only_when_stale() -> None:
    store = Slow(7)
    value = LastKnown(store, 0, clock=Clock())
    assert value.kick() is True and value.kick() is True
    await asyncio.sleep(0)
    assert store.reads == 1 and value.value == 0
    store.release.set()
    assert await value.get() == 7 and store.reads == 1
    assert value.kick() is False, "fresh: nothing to read"


def test_kick_without_a_running_loop_does_nothing() -> None:
    assert LastKnown(Store(1), 0, clock=Clock()).kick() is False


async def test_latest_serves_the_last_known_value_at_once_and_refreshes_behind_it() -> None:
    clock = Clock()
    store = Slow(2)
    value = LastKnown(store, 0, ttl_s=10.0, clock=clock)
    value.prime(1)
    clock.t += 11
    assert await value.latest() == 1, "stale: served at once"
    await asyncio.sleep(0)
    assert store.reads == 1
    assert await value.latest() == 1 and store.reads == 1, "one read in flight"
    store.release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert await value.latest() == 2 and store.reads == 1


async def test_latest_waits_only_the_cold_wait_before_the_first_read() -> None:
    store = Slow(2)
    value = LastKnown(store, 0, clock=Clock())
    assert await value.latest(cold_wait_s=0.01) == 0, "the first read did not land in time"
    assert store.reads == 1 and not value.known
    store.release.set()
    assert await value.latest(cold_wait_s=1.0) == 2 and store.reads == 1, "the same read, now landed"


def test_a_read_left_on_a_finished_loop_is_not_awaited() -> None:
    store = Store(1, 2)
    clock = Clock()
    value = LastKnown(store, 0, ttl_s=10.0, clock=clock)
    assert asyncio.run(value.get()) == 1
    clock.t += 11
    assert asyncio.run(value.get()) == 2 and store.reads == 2
