"""Priority on the limiter: a better class is served first, in one process and across a `SlotStore`."""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path
from typing import Any

import pytest

from llm_ports.call import request_for, roles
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
        assert lim.free("g") == 1

    async def test_an_unknown_class_is_refused_before_any_wait(self) -> None:
        with pytest.raises(ValueError, match="unknown priority"):
            async with LocalLimiter({"g": 1}).slot("g", "urgent"):  # type: ignore[arg-type]
                pass


class TestMemorySlotStore:
    async def test_it_meets_the_store_contract(self) -> None:
        assert "better_class_first" in await check_slot_store(MemorySlotStore)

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
        lim = SharedLimiter(store, {"g": 1}, poll_s=0.005, poll_max_s=0.01, lease_s=0.06)
        async with lim.slot("g"):
            await asyncio.sleep(0.2)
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

    def test_a_table_that_names_no_class_keeps_its_fingerprint(self) -> None:
        plain = self._table("interactive")
        del plain["tiers"]["local"]["priority"]
        on_disk = load_tiers(Path(__file__).parent.parent / "fixtures" / "llm_tiers_v2.toml")
        assert load_tiers(plain).fingerprint() == on_disk.fingerprint()
        assert load_tiers(self._table("interactive")).fingerprint() != on_disk.fingerprint()

    def test_an_unknown_class_in_the_table_is_refused(self) -> None:
        with pytest.raises(TableInvalid, match="priority"):
            load_tiers(self._table("urgent"))
