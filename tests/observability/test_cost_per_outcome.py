"""usage_ledger.cost_per_outcome: unmeasured is not free, nothing accepted is not zero cost,
an unpriced call understates, and a total adds only what it knows."""

from __future__ import annotations

from llm_ports.observability.usage_ledger import Outcome, OutcomeCost, cost_per_outcome, outcome_totals
from llm_ports.ports._ledger import NameUsage


def _usage(name: str | None, usd: float, *, n: int = 10, unpriced: int = 0) -> NameUsage:
    return NameUsage(name, n, 0, 0, usd, unpriced, 0, None, None)


def test_a_name_the_ledger_never_saw_has_no_cost_not_zero_cost() -> None:
    (row,) = cost_per_outcome([Outcome("research", 1567, 1500, 87120.0)], [])
    assert (row.cost_known, row.usd, row.usd_per_accepted) == (False, None, None)
    assert row.compute_seconds_per_accepted == 58.08


def test_an_unreadable_ledger_leaves_every_cost_unknown() -> None:
    (row,) = cost_per_outcome([Outcome("research", 10, 5)], None)
    assert (row.cost_known, row.usd) == (False, None)
    assert outcome_totals([row], ledger_readable=False).complete is False


def test_nothing_accepted_has_a_cost_and_no_cost_per_accepted() -> None:
    (row,) = cost_per_outcome([Outcome("picky", 300, 0, 900.0)], [_usage("picky", 4.5)])
    assert (row.usd, row.usd_per_accepted, row.compute_seconds_per_accepted) == (4.5, None, None)


def test_cost_divides_by_accepted_runs_only() -> None:
    (row,) = cost_per_outcome([Outcome("post", 100, 40)], [_usage("post", 2.0)])
    assert (row.usd_per_accepted, row.cost_understated) == (0.05, False)


def test_an_unpriced_call_marks_the_sum_understated() -> None:
    (row,) = cost_per_outcome([Outcome("nano", 777, 700)], [_usage("nano", 0.01, n=777, unpriced=774)])
    assert (row.cost_known, row.cost_understated) == (True, True)


def test_a_name_with_cost_and_no_outcome_is_a_row_with_no_rate() -> None:
    rows = cost_per_outcome(
        [Outcome("post", 5, 5, 10.0)], [_usage("post", 1.0), _usage("triage", 3.0), _usage(None, 9.0)]
    )
    assert [r.name for r in rows] == ["post", None, "triage"]  # unnamed spend is a row, never dropped
    triage = rows[2]
    assert (triage.outcome, triage.usd, triage.usd_per_accepted, triage.compute_seconds_per_accepted) == (
        None,
        3.0,
        None,
        None,
    )


def test_rows_sort_by_compute_then_cost_and_an_unknown_stays_none() -> None:
    rows = cost_per_outcome(
        [Outcome("small", 1, 1, 5.0), Outcome("big", 1, 1, 500.0), Outcome("unmetered", 1, 1)],
        [_usage("unmetered", 2.0), _usage("ledger-only", 7.0)],
    )
    assert [r.name for r in rows] == ["big", "small", "ledger-only", "unmetered"]
    assert rows[3].outcome is not None and rows[3].outcome.compute_seconds is None


def test_totals_add_what_is_known_and_count_what_is_not() -> None:
    rows = cost_per_outcome(
        [Outcome("a", 10, 8, 3600.0), Outcome("b", 4, 0), Outcome("c", 2, 2, 1800.0)],
        [_usage("a", 1.5), _usage("ledger-only", 0.5)],
    )
    t = outcome_totals(rows, ledger_readable=True)
    assert (t.names, t.compute_seconds, t.compute_unknown) == (4, 5400.0, 2)
    assert (t.usd, t.usd_unknown, t.accepted, t.priced) == (2.0, 2, 10, 1)
    assert (sorted(t.running_without_cost), t.complete) == (["b", "c"], False)


def test_totals_are_complete_only_when_every_running_name_has_a_cost() -> None:
    rows = cost_per_outcome([Outcome("a", 1, 1)], [_usage("a", 0.1)])
    assert outcome_totals(rows, ledger_readable=True).complete is True
    assert outcome_totals(rows, ledger_readable=False).complete is False
    assert outcome_totals([OutcomeCost("idle", Outcome("idle", 0, 0), None)], ledger_readable=True).complete is True
