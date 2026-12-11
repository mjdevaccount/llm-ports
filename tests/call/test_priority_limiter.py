"""Priority on the limiter: a better class is served first, in one process and across a `SlotStore`."""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path
from typing import Any

import pytest

from llm_ports.call import chat_request_for, request_for, roles
from llm_ports.call._fallback import chain_of
from llm_ports.call.resilience import LocalLimiter, SharedLimiter
from llm_ports.call.roles import TableInvalid, load_tiers
from llm_ports.ports import PRIORITIES, Limiter, SlotStore, SlotWaitExceeded, priority_rank
from llm_ports.testing import MemorySlotStore
from llm_ports.testing.conformance import check_limiter, check_slot_store


class TestVocabulary:
    def test_interactive_is_served_first(self) -> None:
        assert PRIORITIES == ("interactive", "standard", "background")
        assert [priority_rank(p) for p in PRIORITIES] == [0, 1, 2]

    def test_an_unknown_class_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown priority"):
            priority_rank("urgent")  # type: ignore[arg-type]


async def _order(lim: Limiter, arrivals: list[tuple[str, Any]]) -> list[str]:
    """Hold the one slot, queue `arrivals` in order, release, and return who ran in what order."""
    ran: list[str] = []
    gate = asyncio.Event()

    async def holder() -> None:
        async with lim.slot("g"):
            await gate.wait()

    async def one(name: str, priority: Any) -> None:
        async with lim.slot("g", priority):
            ran.append(name)

    first = asyncio.create_task(holder())
    await asyncio.sleep(0.01)
    tasks = []
    for name, priority in arrivals:
        tasks.append(asyncio.create_task(one(name, priority)))
        await asyncio.sleep(0.01)
    gate.set()
    await asyncio.gather(first, *tasks)
    return ran


class TestLocalLimiter:
    async def test_a_better_class_jumps_the_queue(self) -> None:
        lim = LocalLimiter({"g": 1})
        got = await _order(
            lim, [("bg1", "background"), ("std", "standard"), ("bg2", "background"), ("live", "interactive")]
        )
        assert got == ["live", "std", "bg1", "bg2"]

    async def test_one_class_is_first_come_first_served(self) -> None:
        lim = LocalLimiter({"g": 1})
        assert await _order(lim, [("a", "standard"), ("b", "standard"), ("c", "standard")]) == ["a", "b", "c"]

    async def test_a_wait_that_times_out_leaves_the_queue(self) -> None:
        lim = LocalLimiter({"g": 1}, max_wait_s=0.01)
        async with lim.slot("g"):
            with pytest.raises(SlotWaitExceeded):
                async with lim.slot("g", "interactive"):
                    pass
            assert lim.waiting("g") == 0
        assert lim.free("g") == 1

    async def test_a_cancelled_waiter_does_not_swallow_the_slot(self) -> None:
        lim = LocalLimiter({"g": 1})
        gate = asyncio.Event()

        async def hold() -> None:
            async with lim.slot("g"):
                await gate.wait()

        async def wait() -> None:
            async with lim.slot("g"):
                pass

        h = asyncio.create_task(hold())
        await asyncio.sleep(0.01)
        w = asyncio.create_task(wait())
        await asyncio.sleep(0.01)
        w.cancel()
        gate.set()
        await asyncio.gather(h, w, return_exceptions=True)
        assert w.cancelled()
        assert lim.free("g") == 1 and lim.waiting("g") == 0

    async def test_a_waiter_cancelled_as_the_slot_frees_is_still_cancelled(self) -> None:
        lim = LocalLimiter({"g": 1})
        gate = asyncio.Event()

        async def hold() -> None:
            async with lim.slot("g"):
                await gate.wait()

        async def wait() -> None:
            async with lim.slot("g"):
                pass

        h = asyncio.create_task(hold())
        await asyncio.sleep(0.01)
        w = asyncio.create_task(wait())
        await asyncio.sleep(0.01)
        gate.set()  # the holder's release and the waiter's cancel land in one tick, release first
        w.cancel()
        got = await asyncio.gather(h, w, return_exceptions=True)
        assert w.cancelled(), got
        assert lim.free("g") == 1 and lim.waiting("g") == 0

    async def test_a_slot_handed_to_a_cancelled_waiter_goes_to_the_next(self) -> None:
        lim = LocalLimiter({"g": 1})
        gate = asyncio.Event()
        ran: list[str] = []

        async def hold() -> None:
            async with lim.slot("g"):
                await gate.wait()

        async def wait(name: str) -> None:
            async with lim.slot("g"):
                ran.append(name)

        h = asyncio.create_task(hold())
        await asyncio.sleep(0.01)
        first = asyncio.create_task(wait("first"))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(wait("second"))
        await asyncio.sleep(0.01)
        gate.set()
        await asyncio.sleep(0)  # the holder released: the slot is now `first`'s, which has not run yet
        first.cancel()
        async with asyncio.timeout(2.0):  # a slot lost here would leave `second` waiting for ever
            await asyncio.gather(h, first, second, return_exceptions=True)
        assert first.cancelled() and ran == ["second"]
        assert lim.free("g") == 1

    async def test_one_failing_call_in_a_group_fails_alone(self) -> None:
        lim = LocalLimiter({"g": 2})

        async def one(i: int) -> None:
            async with lim.slot("g"):
                await asyncio.sleep(0.01)
                if i == 0:
                    raise RuntimeError("the one that fails")

        with pytest.raises(ExceptionGroup) as caught:
            async with asyncio.TaskGroup() as tg:
                for i in range(8):
                    tg.create_task(one(i))
        assert [type(e) for e in caught.value.exceptions] == [RuntimeError]
        assert lim.free("g") == 2

    async def test_an_unknown_class_is_refused_before_any_wait(self) -> None:
        with pytest.raises(ValueError, match="unknown priority"):
            async with LocalLimiter({"g": 1}).slot("g", "urgent"):  # type: ignore[arg-type]
                pass


class TestMemorySlotStore:
    async def test_it_meets_the_store_contract(self) -> None:
        assert "better_class_first" in await check_slot_store(MemorySlotStore)

    async def test_the_contract_check_refuses_a_store_that_breaks_it(self) -> None:
        class LastClaimOrder(MemorySlotStore):  # an upsert that rewrites the time a waiter joined
            async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
                me = self._live(group).get(holder)
                if me is not None and not me.held:
                    self._seq += 1
                    me.since = self._seq
                return await super().claim(group, holder, size=size, rank=rank, lease_s=lease_s)

        class NeverLapses(MemorySlotStore):
            def __init__(self) -> None:
                super().__init__(clock=lambda: 0.0)

        class ReleaseKeepsWaiters(MemorySlotStore):
            async def release(self, group: str, holder: str) -> None:
                me = self._groups.get(group, {}).get(holder)
                if me is not None and me.held:
                    await super().release(group, holder)

        class OneCount(MemorySlotStore):  # every group counted together
            async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
                return await super().claim("all", f"{group}/{holder}", size=size, rank=rank, lease_s=lease_s)

            async def renew(self, group: str, holder: str, *, lease_s: float) -> bool:
                return await super().renew("all", f"{group}/{holder}", lease_s=lease_s)

            async def release(self, group: str, holder: str) -> None:
                await super().release("all", f"{group}/{holder}")

            async def load(self, group: str) -> tuple[int, int]:
                return await super().load("all")

        class HeadOnly(MemorySlotStore):  # a free slot waits for the head of the queue to ask
            async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
                live = self._live(group)
                me = live.get(holder)
                if me is not None and not me.held:
                    if any(not e.held and (e.rank, e.since) < (me.rank, me.since) for e in live.values()):
                        return False
                return await super().claim(group, holder, size=size, rank=rank, lease_s=lease_s)

        for broken, check in (
            (LastClaimOrder, "first_come_first_served"),
            (NeverLapses, "lease_lapses"),
            (ReleaseKeepsWaiters, "release_leaves_queue"),
            (OneCount, "groups_apart"),
            (HeadOnly, "free_slots_serve_the_queue"),
        ):
            with pytest.raises(AssertionError, match=check):
                await check_slot_store(broken)

    async def test_two_free_slots_serve_two_waiters_in_either_order(self) -> None:
        store = MemorySlotStore()
        for holder in ("h1", "h2"):
            assert await store.claim("g", holder, size=2, rank=1, lease_s=30)
        for holder in ("w1", "w2", "w3"):
            assert not await store.claim("g", holder, size=2, rank=1, lease_s=30)
        await store.release("g", "h1")
        await store.release("g", "h2")
        assert not await store.claim("g", "w3", size=2, rank=1, lease_s=30)
        assert await store.claim("g", "w2", size=2, rank=1, lease_s=30)
        assert await store.claim("g", "w1", size=2, rank=1, lease_s=30)

    async def test_a_lapsed_holder_frees_its_slot(self) -> None:
        now = [0.0]
        store = MemorySlotStore(clock=lambda: now[0])
        assert await store.claim("g", "dead", size=1, rank=1, lease_s=10)
        assert not await store.claim("g", "next", size=1, rank=1, lease_s=10)
        now[0] = 10.1
        assert not await store.renew("g", "dead", lease_s=10)
        assert await store.claim("g", "next", size=1, rank=1, lease_s=10)

    async def test_a_lapsed_waiter_no_longer_blocks_the_queue(self) -> None:
        now = [0.0]
        store = MemorySlotStore(clock=lambda: now[0])
        assert await store.claim("g", "holder", size=1, rank=1, lease_s=100)
        assert not await store.claim("g", "gone", size=1, rank=0, lease_s=10)
        now[0] = 11.0
        await store.release("g", "holder")
        assert await store.claim("g", "late", size=1, rank=2, lease_s=10)

    async def test_a_repeated_claim_keeps_its_place(self) -> None:
        store = MemorySlotStore()
        assert await store.claim("g", "holder", size=1, rank=1, lease_s=30)
        assert not await store.claim("g", "first", size=1, rank=1, lease_s=30)
        assert not await store.claim("g", "second", size=1, rank=1, lease_s=30)
        assert not await store.claim("g", "first", size=1, rank=1, lease_s=30)
        await store.release("g", "holder")
        assert not await store.claim("g", "second", size=1, rank=1, lease_s=30)
        assert await store.claim("g", "first", size=1, rank=1, lease_s=30)


def _shared(store: SlotStore, **kw: Any) -> SharedLimiter:
    return SharedLimiter(store, {"g": 1}, poll_s=0.005, poll_max_s=0.01, lease_s=0.3, **kw)


class _Broken:
    async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
        raise ConnectionError("store down")

    async def renew(self, group: str, holder: str, *, lease_s: float) -> bool:
        raise ConnectionError("store down")

    async def release(self, group: str, holder: str) -> None:
        raise ConnectionError("store down")

    async def load(self, group: str) -> tuple[int, int]:
        raise ConnectionError("store down")


class TestSharedLimiter:
    async def test_it_meets_the_limiter_contract(self) -> None:
        store = MemorySlotStore()
        assert await check_limiter(lambda: SharedLimiter(store, {}, default=1))

    async def test_the_limiter_check_refuses_one_that_takes_no_priority(self) -> None:
        class Old:
            def slot(self, group: str) -> Any:
                return LocalLimiter({}).slot(group)

        with pytest.raises(AssertionError, match="takes_priority"):
            await check_limiter(Old)

    async def test_two_limiters_on_one_store_share_the_slot(self) -> None:
        store = MemorySlotStore()
        a, b = _shared(store), _shared(store)
        live = peak = 0

        async def one(lim: SharedLimiter) -> None:
            nonlocal live, peak
            async with lim.slot("g"):
                live += 1
                peak = max(peak, live)
                await asyncio.sleep(0.01)
                live -= 1

        await asyncio.gather(*(one(lim) for lim in (a, b, a, b, a)))
        assert peak == 1
        assert await store.load("g") == (0, 0)

    async def test_a_better_class_in_another_process_goes_first(self) -> None:
        store = MemorySlotStore()
        a, b = _shared(store), _shared(store)
        ran: list[str] = []
        gate = asyncio.Event()

        async def hold() -> None:
            async with a.slot("g"):
                await gate.wait()

        async def one(lim: SharedLimiter, name: str, priority: Any) -> None:
            async with lim.slot("g", priority):
                ran.append(name)

        h = asyncio.create_task(hold())
        await asyncio.sleep(0.02)
        bg = asyncio.create_task(one(a, "fill", "background"))
        await asyncio.sleep(0.02)
        live = asyncio.create_task(one(b, "person", "interactive"))
        await asyncio.sleep(0.02)
        gate.set()
        await asyncio.gather(h, bg, live)
        assert ran == ["person", "fill"]

    async def test_a_held_slot_outlives_its_lease_by_renewing(self) -> None:
        store = MemorySlotStore()
        lim = SharedLimiter(store, {"g": 1}, poll_s=0.005, poll_max_s=0.01, lease_s=0.3)
        async with lim.slot("g"):
            await asyncio.sleep(0.7)
            assert await store.load("g") == (1, 0)
        assert lim.stats()["slot_lost"] == 0

    async def test_a_wait_past_the_bound_leaves_the_queue(self) -> None:
        store = MemorySlotStore()
        lim = _shared(store, max_wait_s=0.03)
        async with lim.slot("g"):
            with pytest.raises(SlotWaitExceeded):
                async with lim.slot("g"):
                    pass
            assert await store.load("g") == (1, 0)

    async def test_a_cancelled_call_releases_its_slot(self) -> None:
        store = MemorySlotStore()
        lim = _shared(store)

        async def hold() -> None:
            async with lim.slot("g"):
                await asyncio.sleep(10)

        t = asyncio.create_task(hold())
        await asyncio.sleep(0.02)
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        assert await store.load("g") == (0, 0)

    async def test_a_store_that_raises_lets_the_call_run_and_says_so(self) -> None:
        events: list[tuple[str, dict[str, Any]]] = []
        lim = _shared(_Broken(), on_event=lambda _level, name, fields: events.append((name, dict(fields))))
        async with lim.slot("g") as waited:
            assert waited >= 0
        assert lim.stats()["slot_store_failed"] == 1
        assert ("slot_store_failed", {"group": "g", "error": "ConnectionError"}) in events

    async def test_a_lapsed_lease_is_counted_and_said(self) -> None:
        now = [0.0]
        store = MemorySlotStore(clock=lambda: now[0])
        events: list[str] = []
        lim = SharedLimiter(
            store,
            {"g": 1},
            poll_s=0.005,
            poll_max_s=0.01,
            lease_s=0.06,
            on_event=lambda _level, name, _fields: events.append(name),
        )
        async with lim.slot("g"):
            now[0] = 1.0  # the store's clock ran past the lease before any renewal reached it
            await asyncio.sleep(0.1)
        assert lim.stats()["slot_lost"] == 1 and events == ["slot_lost"]

    async def test_a_renewal_that_raises_is_said_and_the_call_goes_on(self) -> None:
        class NoRenew(MemorySlotStore):
            async def renew(self, group: str, holder: str, *, lease_s: float) -> bool:
                raise ConnectionError("store down")

        events: list[str] = []
        lim = SharedLimiter(
            NoRenew(),
            {"g": 1},
            poll_s=0.005,
            poll_max_s=0.01,
            lease_s=0.06,
            on_event=lambda _level, name, _fields: events.append(name),
        )
        async with lim.slot("g"):
            await asyncio.sleep(0.05)
        assert "slot_store_failed" in events and lim.stats()["slot_lost"] == 0

    async def test_a_cancel_landing_as_the_block_exits_is_not_swallowed(self) -> None:
        lim = _shared(MemorySlotStore())
        loop = asyncio.get_running_loop()
        went_on: list[str] = []

        async def call() -> None:
            async with lim.slot("g"):
                task = asyncio.current_task()
                assert task is not None
                loop.call_soon(task.cancel)  # lands one tick after the body ends
            went_on.append("ran past the block")
            await asyncio.sleep(0)
            went_on.append("and kept going")

        t = asyncio.create_task(call())
        await asyncio.gather(t, return_exceptions=True)
        assert t.cancelled() and went_on == []

    async def test_a_store_error_mid_wait_drops_the_place_in_the_queue(self) -> None:
        class Blip(MemorySlotStore):
            polls = 0

            async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
                if rank == 0:
                    self.polls += 1
                    if self.polls == 3:
                        raise ConnectionError("one blip")
                return await super().claim(group, holder, size=size, rank=rank, lease_s=lease_s)

        store = Blip()
        lim = SharedLimiter(store, {"g": 1}, poll_s=0.005, poll_max_s=0.01, lease_s=30.0)
        gate, done = asyncio.Event(), asyncio.Event()

        async def hold() -> None:
            async with lim.slot("g"):
                await gate.wait()

        async def blipped() -> None:  # waits, its third look fails, it runs without a slot
            async with lim.slot("g", "interactive"):
                await done.wait()

        async def behind() -> float:
            async with lim.slot("g") as waited:
                return waited

        h = asyncio.create_task(hold())
        await asyncio.sleep(0.02)
        b = asyncio.create_task(blipped())
        await asyncio.sleep(0.1)
        assert lim.stats()["slot_store_failed"] == 1
        s = asyncio.create_task(behind())
        await asyncio.sleep(0.02)
        gate.set()
        waited = await asyncio.wait_for(s, 2.0)  # with the ghost entry left in, this is the 30 s lease
        done.set()
        await asyncio.gather(h, b)
        assert waited < 1.0
        assert await store.load("g") == (0, 0)

    async def test_a_store_that_never_answers_does_not_hold_the_call(self) -> None:
        class Hung(MemorySlotStore):
            async def claim(self, group: str, holder: str, *, size: int, rank: int, lease_s: float) -> bool:
                await asyncio.Event().wait()
                return True

            async def release(self, group: str, holder: str) -> None:
                await asyncio.Event().wait()

        lim = SharedLimiter(Hung(), {"g": 1}, poll_s=0.005, poll_max_s=0.01, lease_s=0.3, store_timeout_s=0.05)

        async def call() -> str:
            async with lim.slot("g"):
                return "ran"

        assert await asyncio.wait_for(call(), 1.0) == "ran"
        assert lim.stats()["slot_store_failed"] == 1

    async def test_a_release_that_never_answers_is_bounded(self) -> None:
        class HungRelease(MemorySlotStore):
            async def release(self, group: str, holder: str) -> None:
                await asyncio.Event().wait()

        events: list[str] = []
        lim = SharedLimiter(
            HungRelease(),
            {"g": 1},
            poll_s=0.005,
            poll_max_s=0.01,
            lease_s=0.3,
            store_timeout_s=0.05,
            on_event=lambda _level, name, _fields: events.append(name),
        )

        async def call() -> None:
            async with lim.slot("g"):
                pass

        await asyncio.wait_for(call(), 1.0)
        assert events == ["slot_store_failed"]

    def test_a_poll_too_slow_for_the_lease_is_refused(self) -> None:
        with pytest.raises(ValueError, match="third of lease_s"):
            SharedLimiter(MemorySlotStore(), {"g": 1}, lease_s=3.0, poll_max_s=2.0)


class TestTierPriority:
    @staticmethod
    def _table(priority: str) -> dict[str, Any]:
        raw = tomllib.loads((Path(__file__).parent.parent / "fixtures" / "llm_tiers_v2.toml").read_text("utf-8"))
        raw["tiers"]["local"]["priority"] = priority
        return raw

    def test_a_tier_names_its_class_and_the_request_carries_it(self) -> None:
        table = load_tiers(self._table("interactive"))
        other = next(n for n in table.tiers if n != "local")

        class Role(roles.Role):
            TIERS = table.tiers

        assert table.tiers["local"].priority == "interactive"
        assert request_for(Role("a", tier="local"), prompt="p").priority == "interactive"
        assert request_for(Role("b", tier=other), prompt="p").priority == "standard"
        assert request_for(Role("c", tier="local", priority="background"), prompt="p").priority == "background"
        assert chat_request_for(Role("d", tier="local"), messages=[]).priority == "interactive"
        assert chat_request_for(Role("e", tier=other), messages=[]).priority == "standard"
        with pytest.raises(ValueError, match="unknown priority"):
            Role("f", tier="local", priority="urgent")  # type: ignore[arg-type]

    def test_a_fallback_tier_keeps_the_priority_the_call_started_with(self) -> None:
        table = load_tiers(self._table("interactive"))

        class Role(roles.Role):
            TIERS = table.tiers

        chain = list(chain_of(Role("a", tier="local")))
        assert [r.tier for r in chain] == ["local", "cloud"] and table.tiers["cloud"].priority is None
        assert [r.resolved_priority for r in chain] == ["interactive", "interactive"]

    def test_a_table_that_names_no_class_keeps_its_fingerprint(self) -> None:
        on_disk = load_tiers(Path(__file__).parent.parent / "fixtures" / "llm_tiers_v2.toml")
        assert on_disk.fingerprint() == "da6e0e27aa1fa819"  # what this fixture hashed to before tiers had a class
        assert load_tiers(self._table("interactive")).fingerprint() != on_disk.fingerprint()

    def test_an_unknown_class_in_the_table_is_refused(self) -> None:
        with pytest.raises(TableInvalid, match="priority"):
            load_tiers(self._table("urgent"))
