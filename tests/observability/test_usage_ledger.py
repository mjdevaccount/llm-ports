"""observability.usage_ledger -- the folds that keep a ledger read honest: a full page is
unreadable, priced is a lower bound, unpriced is counted per (name, model) cell and a slice gets
an upper bound of it, untokened is counted, an unreported side stays None."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from llm_ports.observability.usage_ledger import (
    LedgerRow,
    full_page,
    newest,
    priced_cells,
    rollup_days,
    rollup_names,
)

T9, T11 = datetime(2026, 3, 4, 9, tzinfo=UTC), datetime(2026, 3, 4, 11, tzinfo=UTC)


def test_full_page_is_at_or_over_the_cap() -> None:
    assert (full_page(99, 100), full_page(100, 100), full_page(101, 100)) == (False, True, True)


def test_priced_is_the_max_over_cost_keys_a_lower_bound() -> None:
    got = priced_cells([("a", "m", 5), ("a", "m", 4.0), ("b", "m", 1), ("a", "n", 2)])
    assert got == {("a", "m"): 5, ("b", "m"): 1, ("a", "n"): 2}


def test_a_cost_sum_does_not_hide_unpriced_calls() -> None:
    rows = [LedgerRow("a", "m", T9, calls=777, cost_usd=0.03, tokens=10)]
    (u,) = rollup_names(rows, errors={}, priced={("a", "m"): 3})
    assert (u.n, u.cost_usd, u.n_unpriced) == (777, 0.03, 774)


def test_no_priced_read_makes_every_call_unpriced_and_no_row_means_none_priced() -> None:
    rows = [LedgerRow("a", "m", T9, calls=4, tokens=1), LedgerRow("b", "m", T9, calls=2, tokens=1)]
    assert [u.n_unpriced for u in rollup_names(rows, errors={}, priced=None)] == [4, 2]
    assert [u.n_unpriced for u in rollup_names(rows, errors={}, priced={("a", "m"): 9})] == [0, 2]


def test_a_day_slice_gets_an_upper_bound_of_its_cells_unpriced() -> None:
    rows = [
        LedgerRow("a", "m", datetime(2026, 3, 3, tzinfo=UTC), calls=6, tokens=1),
        LedgerRow("a", "m", datetime(2026, 3, 4, tzinfo=UTC), calls=2, tokens=1),
    ]
    got = rollup_days(rows, priced={("a", "m"): 5})
    assert [(d.day, d.n_unpriced) for d in got] == [(date(2026, 3, 4), 2), (date(2026, 3, 3), 3)]


def test_a_zero_token_cell_is_counted_untokened() -> None:
    rows = [LedgerRow("a", "m", T9, calls=3), LedgerRow("a", "n", T9, calls=2, tokens=5)]
    (u,) = rollup_names(rows, errors={"a": 1}, priced=None)
    assert (u.n, u.n_untokened, u.n_err, u.tokens) == (5, 3, 1, 5)


def test_an_unreported_side_is_none_and_a_reported_zero_is_zero() -> None:
    day = datetime(2026, 3, 4, tzinfo=UTC)
    (bare,) = rollup_days([LedgerRow("a", "m", day, calls=1)], priced=None)
    (zero,) = rollup_days([LedgerRow("a", "m", day, calls=1, input_tokens=0, output_tokens=0)], priced=None)
    assert (bare.input_tokens, bare.output_tokens, zero.input_tokens, zero.output_tokens) == (None, None, 0, 0)


def test_names_sort_newest_first_with_no_bucket_last() -> None:
    rows = [
        LedgerRow("old", "m", T9, calls=1),
        LedgerRow("none", "m", None, calls=1),
        LedgerRow("new", "m", T11, calls=1, latency_ms=250),
    ]
    got = rollup_names(rows, errors={}, priced=None)
    assert [u.name for u in got] == ["new", "old", "none"]
    assert got[0].avg_latency_s == pytest.approx(0.25)


def test_a_name_with_no_calls_has_no_latency() -> None:
    (u,) = rollup_names([LedgerRow("a", "m", T9, calls=0)], errors={}, priced=None)
    assert (u.n, u.avg_latency_s) == (0, None)


def test_days_sort_newest_then_costliest_with_no_day_last() -> None:
    rows = [
        LedgerRow("cheap", "m", T9, calls=1, cost_usd=0.01),
        LedgerRow("dear", "m", T9, calls=1, cost_usd=0.5),
        LedgerRow("lost", "m", None, calls=1, cost_usd=9.0),
        LedgerRow("prev", "m", datetime(2026, 3, 3, tzinfo=UTC), calls=1),
    ]
    assert [d.name for d in rollup_days(rows, priced=None)] == ["dear", "cheap", "prev", "lost"]


def test_newest_ignores_missing_buckets() -> None:
    assert (newest([None, T9, T11, None]), newest([None]), newest([])) == (T11, None, None)


@pytest.mark.parametrize("field", ["calls", "cost_usd", "tokens", "input_tokens", "output_tokens", "latency_ms"])
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_a_row_refuses_a_non_finite_number(field: str, value: float) -> None:
    kw = {"calls": 1.0, field: value}
    with pytest.raises(ValueError, match="non-finite"):
        LedgerRow("a", "m", T9, **kw)


def test_priced_cells_refuses_a_non_finite_count() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        priced_cells([("a", "m", float("nan"))])


def test_finite_rows_whose_sums_overflow_raise_as_documented() -> None:
    rows = [LedgerRow("a", "m", None, 1e308, tokens=1.0)] * 2
    with pytest.raises(OverflowError):
        rollup_names(rows, errors={}, priced=None)
    with pytest.raises(OverflowError):
        rollup_days(rows, priced=None)
