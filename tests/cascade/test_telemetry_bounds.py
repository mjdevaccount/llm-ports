"""telemetry and bounds: rates, windows, the health verdict, exact bounds and calibration."""

from __future__ import annotations

import math
import random

import pytest

from llm_ports.cascade import Tally, calibrate, health, lower_bound, rates, upper_bound, window
from llm_ports.cascade.bounds import betainc
from llm_ports.cascade.telemetry import fold


def _counts(coded: int, model: int, abstain: int) -> dict[str, int]:
    tally = Tally()
    tally.bump("coded", coded)
    tally.bump("model", model)
    tally.bump("abstain", abstain)
    return tally.snapshot()


def test_rates_are_over_decided_requests_and_none_when_there_are_none() -> None:
    assert rates(_counts(60, 30, 10)) == {"no_model_rate": 0.6, "model_rate": 0.3, "abstain_rate": 0.1}
    assert set(rates(_counts(0, 0, 0)).values()) == {None}
    assert set(rates({"coded": 1}).values()) == {None}
    assert set(rates({"coded": True, "model": 1, "abstain": 1}).values()) == {None}


def test_a_collapsing_no_model_rate_or_a_spiking_abstain_rate_fails() -> None:
    kw = {"min_decided": 50, "min_no_model_rate": 0.4, "max_abstain_rate": 0.15}
    then = _counts(600, 300, 100)
    assert health(then, subject="tickets", **kw).decision == "pass"
    collapsed = window(_counts(610, 390, 100), then)  # the window: 10 coded of 100
    verdict = health(collapsed, **kw)
    assert (verdict.decision, verdict.blocker) == ("fail", "no_model_rate")
    spiked = window(_counts(660, 330, 160), then)  # 60 abstains in 150
    assert health(spiked, **kw).blocker == "abstain_rate"
    assert health(window(_counts(601, 300, 100), then), **kw).decision == "insufficient"
    assert health(window(_counts(1, 0, 0), then), **kw).decision == "could_not_run"  # a restart


async def test_a_watcher_with_only_the_ledger_folds_decision_rows() -> None:
    from llm_ports.cascade.telemetry import DECISION_KIND
    from llm_ports.learn.stores import MemoryRunLedger

    ledger = MemoryRunLedger()
    for route, calls, subject in [("coded", 0, "a"), ("model", 2, "a"), ("abstain", 1, "a"), ("model", 1, "b")]:
        await ledger.append(DECISION_KIND, subject=subject, params={}, metrics={"route": route, "model_calls": calls})
    await ledger.append(DECISION_KIND, subject="a", params={}, metrics={"route": "bogus"})
    await ledger.append("other", subject="a", params={}, metrics={"route": "coded"})
    await ledger.append(DECISION_KIND, subject="a", params={}, metrics={"route": "coded", "model_calls": None})
    counts = fold(ledger.rows, lifecycle="a")
    assert counts == {"coded": 2, "model": 1, "abstain": 1, "invalid": 0, "model_calls": 3}
    assert fold(ledger.rows)["model"] == 2
    assert health(counts, min_decided=4, min_no_model_rate=0.6, max_abstain_rate=0.5).blocker == "no_model_rate"


def test_a_tally_refuses_an_unknown_counter() -> None:
    with pytest.raises(KeyError):
        Tally().bump("codde")


def test_exact_bounds_match_closed_forms_and_the_binomial() -> None:
    assert lower_bound(10, 10) == pytest.approx(0.05**0.1)
    assert upper_bound(0, 20) == pytest.approx(1 - 0.05 ** (1 / 20))
    k, n = 3, 40
    u = upper_bound(k, n)
    assert u is not None
    assert sum(math.comb(n, i) * u**i * (1 - u) ** (n - i) for i in range(k + 1)) == pytest.approx(0.05)
    assert lower_bound(0, 5) == 0.0 and upper_bound(5, 5) == 1.0
    assert lower_bound(0, 0) is None and upper_bound(3, 2) is None and lower_bound(1, 2, alpha=1.0) is None
    assert betainc(2, 3, 0.0) == 0.0 and betainc(2, 3, 1.0) == 1.0
    # I_x(a, b) for whole a, b is P(Binomial(a + b - 1, x) >= a): here 1 - 0.1**4 - 4 * 0.9 * 0.1**3
    assert betainc(2, 3, 0.9) == pytest.approx(0.9963)
    assert betainc(2, 3, 0.2) == pytest.approx(1 - 0.8**4 - 4 * 0.2 * 0.8**3)


def test_calibrate_certifies_a_threshold_and_refuses_when_none_holds() -> None:
    rng = random.Random(7)
    scores = [rng.random() for _ in range(4000)]
    cases = [(s, rng.random() < s) for s in scores]
    got = calibrate(cases, max_error=0.1)
    assert got.threshold is not None and got.error_bound is not None and got.error_bound <= 0.1
    assert got.coverage is not None and 0 < got.coverage < 1
    accepted = [c for s, c in cases if s >= got.threshold]
    assert len(accepted) == got.accepted and accepted.count(False) == got.errors
    assert calibrate([], max_error=0.1).reason == "no calibration cases"
    assert calibrate(cases[:20], max_error=0.1).threshold is None
    bad = [(0.99, False)] * 100
    assert "error bound" in calibrate(bad, max_error=0.1).reason
    assert calibrate(cases, max_error=0.0).threshold is None
    assert calibrate([(math.nan, True)], max_error=0.1).reason == "no calibration cases"
