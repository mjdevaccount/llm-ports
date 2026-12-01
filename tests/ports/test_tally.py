"""measured_tokens / strict_sum / not_the_input: unknown is never zero, and only the item's own fault charges it."""

from __future__ import annotations

from typing import Any

import pytest

from llm_ports.ports import (
    NOT_THE_INPUT_OUTCOMES,
    Generated,
    Usage,
    failure,
    measured_tokens,
    not_the_input,
    strict_sum,
)


def _ok(usage: Usage | None) -> Generated[Any]:
    return Generated(value={"a": 1}, outcome="ok", model="m", usage_v2=usage)


class TestMeasuredTokens:
    def test_a_complete_usage_is_both_numbers(self) -> None:
        assert measured_tokens(_ok(Usage(input=120, output=30, requests=2))) == (120, 30)

    def test_a_reported_zero_stays_zero(self) -> None:
        assert measured_tokens(_ok(Usage(input=0, output=0, requests=1))) == (0, 0)

    @pytest.mark.parametrize(
        "usage",
        [
            None,
            Usage(),
            Usage(input=120, output=30, requests=2, unmeasured=1),
            Usage(input=120, output=None, requests=1),
        ],
        ids=["no-usage", "no-request", "one-request-unmeasured", "one-side-unknown"],
    )
    def test_anything_less_than_complete_is_unknown_on_both_sides(self, usage: Usage | None) -> None:
        assert measured_tokens(_ok(usage)) == (None, None)


class TestStrictSum:
    def test_known_parts_add(self) -> None:
        assert strict_sum(3, 4) == 7 and strict_sum(0, 0) == 0

    @pytest.mark.parametrize(("a", "b"), [(None, 4), (3, None), (None, None)])
    def test_one_unknown_part_makes_the_total_unknown(self, a: int | None, b: int | None) -> None:
        assert strict_sum(a, b) is None

    def test_it_differs_from_one_calls_request_sum_on_purpose(self) -> None:
        within = Usage(input=None, output=None, requests=1, unmeasured=1) + Usage(input=5, output=2, requests=1)
        assert within.input == 5, "inside one call an unmeasured request leaves the others' total"
        assert strict_sum(None, 5) is None, "across calls an unmeasured call makes the batch total unknown"


class TestNotTheInput:
    def test_the_outcomes_that_never_blame_the_item(self) -> None:
        assert {"gated", "unavailable"} == NOT_THE_INPUT_OUTCOMES
        gated = Generated(value=None, outcome="gated", model="m", failure=failure("gated"))
        down = Generated(value=None, outcome="unavailable", model="m", failure=failure("server"))
        assert not_the_input(gated) and not_the_input(down)

    def test_the_callers_own_bug_is_not_the_items_fault(self) -> None:
        bug = failure("internal", reason="KeyError: 'x'")
        res = Generated(value=None, outcome=bug.outcome, model="m", failure=bug)
        assert not_the_input(res)

    def test_a_reply_the_item_caused_is_charged(self) -> None:
        bad = failure("invalid_output", reason="schema")
        assert not not_the_input(Generated(value=None, outcome=bad.outcome, model="m", failure=bad))
        assert not not_the_input(_ok(Usage(input=1, output=1, requests=1))), "an ok reply blames nothing"
