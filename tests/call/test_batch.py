"""call.batch: bounded fan-out, an outage defers the rest, every item lands in exactly one place."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from llm_ports.call import batch
from llm_ports.call.resilience import FailureBudget
from llm_ports.ports import Generated, Usage, failure


def _ok(n: int = 1) -> Generated[Any]:
    return Generated(value="v", outcome="ok", model="m", usage_v2=Usage(input=10 * n, output=n, requests=1))


def _down() -> Generated[Any]:
    return Generated(value=None, outcome="unavailable", model="m", failure=failure("server"), reason="503")


def _bad() -> Generated[Any]:
    return Generated(value=None, outcome="invalid", model="m", failure=failure("invalid_output"))


def _script(by_item: dict[int, Generated[Any]], seen: list[int] | None = None) -> Any:
    async def call(i: int) -> Generated[Any]:
        if seen is not None:
            seen.append(i)
        await asyncio.sleep(0)
        return by_item.get(i, _ok())

    return call


class TestFate:
    def test_ok_is_done_backend_is_outage_the_rest_is_the_items_fault(self) -> None:
        assert batch.fate(_ok()) == "done"
        assert batch.fate(_down()) == "outage"
        assert batch.fate(Generated(value=None, outcome="gated", model="m", failure=failure("gated"))) == "outage"
        assert batch.fate(_bad()) == "failed"

    def test_the_callers_own_bug_is_not_the_items_fault(self) -> None:
        bug = Generated(value=None, outcome="request_fault", model="m", failure=failure("internal"))
        assert batch.fate(bug) == "outage"


class TestRun:
    async def test_every_item_lands_once_in_the_order_given(self) -> None:
        got = await batch.run(_script({1: _bad()}), range(5), concurrency=2)
        assert [r.item for r in got.done] == [0, 2, 3, 4]
        assert [r.item for r in got.failed] == [1]
        assert got.deferred == ()
        assert got.stopped is None
        assert got.sent == 5

    async def test_never_more_than_concurrency_at_once(self) -> None:
        live = peak = 0

        async def call(_: int) -> Generated[Any]:
            nonlocal live, peak
            live += 1
            peak = max(peak, live)
            await asyncio.sleep(0.001)
            live -= 1
            return _ok()

        await batch.run(call, range(12), concurrency=3)
        assert peak == 3

    async def test_an_outage_defers_the_rest_unsent(self) -> None:
        seen: list[int] = []
        got = await batch.run(_script({1: _down()}, seen), range(6), concurrency=1)
        assert seen == [0, 1]
        assert [r.item for r in got.done] == [0]
        assert got.failed == ()
        assert [(d.item, d.result is not None) for d in got.deferred] == [
            (1, True), (2, False), (3, False), (4, False), (5, False)
        ]  # fmt: skip
        assert got.stopped == "outage: unavailable (503)"
        assert got.sent == 2

    async def test_calls_on_the_wire_at_the_outage_still_finish_and_count(self) -> None:
        release = asyncio.Event()

        async def call(i: int) -> Generated[Any]:
            if i == 0:
                await release.wait()
                return _ok()
            release.set()
            return _down()

        got = await batch.run(call, range(4), concurrency=2)
        assert [r.item for r in got.done] == [0]
        assert [d.item for d in got.deferred] == [1, 2, 3]

    async def test_continue_defers_that_item_alone(self) -> None:
        got = await batch.run(_script({1: _down()}), range(4), concurrency=1, on_outage="continue")
        assert [r.item for r in got.done] == [0, 2, 3]
        assert [d.item for d in got.deferred] == [1]
        assert got.stopped is None

    async def test_an_outage_is_never_charged_to_the_failure_budget(self) -> None:
        budget = FailureBudget(max_consecutive=1)
        await batch.run(_script({0: _down(), 1: _down()}), range(3), concurrency=1, on_outage="continue", budget=budget)
        assert (budget.attempts, budget.failures) == (1, 0)

    async def test_an_exhausted_budget_stops_and_defers_the_rest(self) -> None:
        seen: list[int] = []
        got = await batch.run(
            _script({0: _bad(), 1: _bad()}, seen), range(5), concurrency=1, budget=FailureBudget(max_consecutive=2)
        )
        assert seen == [0, 1]
        assert [r.item for r in got.failed] == [0, 1]
        assert [d.item for d in got.deferred] == [2, 3, 4]
        assert got.stopped == "failure budget: 2 failures in a row (max 2)"

    async def test_tokens_sum_over_sent_calls_and_stay_unknown_once_one_is(self) -> None:
        got = await batch.run(_script({0: _ok(1), 1: _ok(2)}), range(2), concurrency=2)
        assert (got.tokens_in, got.tokens_out, got.unmeasured) == (30, 3, 0)
        got = await batch.run(_script({1: _bad()}), range(2), concurrency=2)
        assert (got.tokens_in, got.tokens_out, got.unmeasured) == (None, None, 1)

    async def test_nothing_to_run_is_an_empty_batch(self) -> None:
        got = await batch.run(_script({}), [], concurrency=2)
        assert got == batch.Batch()
        assert got.fields()["sent"] == 0

    async def test_a_raise_from_call_propagates(self) -> None:
        async def call(i: int) -> Generated[Any]:
            raise KeyError(i)

        with pytest.raises(KeyError) as exc:
            await batch.run(call, range(2), concurrency=2)
        assert isinstance(exc.value.__cause__, ExceptionGroup), "the group is kept as the cause"

    async def test_a_call_that_ends_cancelled_stops_the_run_and_says_so(self) -> None:
        sent: list[int] = []

        async def call(i: int) -> Generated[Any]:
            sent.append(i)
            if i == 1:
                raise asyncio.CancelledError
            return Generated(value="x", outcome="ok")

        got = await batch.run(call, range(4), concurrency=1)
        assert [r.item for r in got.done] == [0] and sent == [0, 1]
        assert [(d.item, d.result) for d in got.deferred] == [(1, None), (2, None), (3, None)]
        assert got.stopped == batch.NO_RESULT

    async def test_cancelling_the_run_still_cancels_it(self) -> None:
        started = asyncio.Event()

        async def call(i: int) -> Generated[Any]:
            started.set()
            await asyncio.sleep(60)
            return Generated(value="x", outcome="ok")

        task = asyncio.ensure_future(batch.run(call, range(2), concurrency=1))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def test_concurrency_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="concurrency"):
            await batch.run(_script({}), range(1), concurrency=0)


class TestOwnResultType:
    async def test_a_judge_and_tokens_read_the_callers_result(self) -> None:
        async def call(i: int) -> dict[str, Any]:
            return {"ok": i != 1, "down": i == 2, "tok": (i, 1)}

        got = await batch.run(
            call,
            range(4),
            concurrency=1,
            judge=lambda r: "outage" if r["down"] else ("done" if r["ok"] else "failed"),
            tokens=lambda r: r["tok"],
        )
        assert [r.item for r in got.done] == [0]
        assert [r.item for r in got.failed] == [1]
        assert [d.item for d in got.deferred] == [2, 3]
        assert got.stopped == "outage"
        assert (got.tokens_in, got.tokens_out) == (3, 3)

    async def test_without_a_judge_a_foreign_result_is_refused(self) -> None:
        async def call(i: int) -> int:
            return i

        with pytest.raises(TypeError, match="judge="):
            await batch.run(call, range(1), concurrency=1)

    def test_fields_are_flat_for_a_log_line(self) -> None:
        assert batch.Batch(stopped="x").fields() == {
            "done": 0, "failed": 0, "deferred": 0, "sent": 0, "stopped": "x",
            "tokens_in": 0, "tokens_out": 0, "unmeasured": 0,
        }  # fmt: skip
