"""InFlight and TurnClock: a running call is visible until it ends, and unknown timing is None, never 0."""

from __future__ import annotations

import asyncio

import pytest

from llm_ports.observability import ELAPSED_DIGITS, InFlight, TurnClock


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class TestInFlight:
    def test_a_call_is_listed_with_its_labels_and_age_while_it_runs(self) -> None:
        clock = _Clock()
        live = InFlight(clock=clock)
        with live.track(category="summary.daily", model="m-small", provider="local") as a:
            clock.t += 2.04
            with live.track(category="tag.batch", model="m-large", provider="gateway") as b:
                clock.t += 1.0
                assert a != b and len(live) == 2
                assert live.snapshot() == [
                    {"category": "summary.daily", "model": "m-small", "provider": "local", "elapsed_s": 3.0},
                    {"category": "tag.batch", "model": "m-large", "provider": "gateway", "elapsed_s": 1.0},
                ]
            assert [e["category"] for e in live.snapshot()] == ["summary.daily"]
        assert live.snapshot() == [] and len(live) == 0
        assert ELAPSED_DIGITS == 1

    def test_an_exception_still_removes_the_entry(self) -> None:
        live = InFlight()
        with pytest.raises(ZeroDivisionError), live.track(category="x"):
            raise ZeroDivisionError
        assert live.snapshot() == []

    async def test_a_cancelled_call_is_removed(self) -> None:
        live = InFlight()
        started = asyncio.Event()

        async def call() -> None:
            with live.track(category="x"):
                started.set()
                await asyncio.sleep(10)

        task = asyncio.create_task(call())
        await started.wait()
        assert len(live) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert live.snapshot() == []


class TestTurnClock:
    def test_only_the_first_event_counts(self) -> None:
        clock = TurnClock(started=10.0)
        assert clock.first_event_s is None
        clock.seen(10.4567)
        clock.seen(12.0)
        assert clock.first_event_s == 0.457

    def test_meta_merges_the_timing_and_the_cache_share_into_the_held_metadata(self) -> None:
        clock = TurnClock(started=0.0)
        clock.seen(0.25)
        held = {"steps": 2, "usage_input": 1000, "usage_cache_read": 750}
        assert clock.meta(held) == {**held, "first_event_s": 0.25, "cache_hit_share": 0.75}

    @pytest.mark.parametrize(
        "held",
        [
            None,
            {},
            {"usage_input": 1000},
            {"usage_cache_read": 0},
            {"usage_input": 0, "usage_cache_read": 0},
            {"usage_input": None, "usage_cache_read": 5},
        ],
        ids=["none", "empty", "no-cache-count", "no-input", "zero-input", "input-unknown"],
    )
    def test_an_unmeasured_side_is_none_never_zero(self, held: dict[str, int | None] | None) -> None:
        meta = TurnClock(started=0.0).meta(held)
        assert meta["cache_hit_share"] is None and meta["first_event_s"] is None

    def test_a_reported_zero_cache_read_is_zero(self) -> None:
        assert TurnClock(started=0.0).meta({"usage_input": 40, "usage_cache_read": 0})["cache_hit_share"] == 0.0
