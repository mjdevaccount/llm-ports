"""The frozen copies still match their new homes in groundwork.

`llm_ports.learn`, `llm_ports.forecast` and the fitting adapters moved to groundwork: the fit side
to `learn-kit` (`learn_kit`), the scoring side to `honesty-stats` (`honesty_stats`). llm-ports keeps
its copies until its fold, because its core (`evals`, `adapters.langfuse.labels`) speaks their
types, and neither package can be a requirement here: both load numpy (the `core-only` job forbids
it) and neither is on PyPI (which refuses a direct-reference requirement).

Two copies of one thing drift. This module is the witness: every public name of a frozen module
exists at its new home, and the same inputs give the same outputs on both sides. A red here means
one side changed: port the fix, or record the divergence in the CHANGELOG on purpose.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import pytest

pytest.importorskip("learn_kit", reason="the dev group installs learn-kit from its groundwork tag")
pytest.importorskip("honesty_stats", reason="the dev group installs honesty-stats from its groundwork tag")

#: Each frozen module and the module(s) its public names now live in.
HOMES: dict[str, tuple[str, ...]] = {
    "llm_ports.learn._types": ("learn_kit._types",),
    "llm_ports.learn._protocols": ("learn_kit._protocols",),
    "llm_ports.learn.gate": ("learn_kit.gate",),
    "llm_ports.learn.loop": ("learn_kit.loop",),
    "llm_ports.learn.registry": ("learn_kit.registry",),
    "llm_ports.learn.stores": ("learn_kit.stores",),
    "llm_ports.learn.examples": ("learn_kit.examples",),
    "llm_ports.learn.stats": ("honesty_stats.agreement", "honesty_stats.multitest"),
    "llm_ports.forecast._types": ("learn_kit.forecast._types", "honesty_stats.forecast"),
    "llm_ports.forecast._estimator": ("learn_kit.forecast._estimator",),
    "llm_ports.forecast.calibrate": ("learn_kit.forecast.calibrate",),
    "llm_ports.forecast.platt": ("learn_kit.forecast.platt",),
    "llm_ports.forecast.hedge": ("learn_kit.forecast.hedge",),
    "llm_ports.forecast.combine": ("learn_kit.forecast.combine", "honesty_stats.forecast.walk"),
    "llm_ports.forecast.score": ("honesty_stats.forecast.score",),
    "llm_ports.forecast.skill": ("honesty_stats.forecast.skill",),
    "llm_ports.forecast.walk": ("honesty_stats.forecast.walk",),
    "llm_ports.adapters.sklearn": ("learn_kit.adapters.sklearn",),
    "llm_ports.adapters.venn_abers": ("learn_kit.adapters.venn_abers",),
    "llm_ports.adapters.river": ("learn_kit.adapters.river",),
    "llm_ports.adapters.optuna": ("learn_kit.adapters.optuna",),
}


@pytest.mark.parametrize("old", sorted(HOMES))
def test_every_public_name_has_a_new_home(old: str) -> None:
    frozen = importlib.import_module(old)
    homes = [importlib.import_module(h) for h in HOMES[old]]
    missing = [n for n in frozen.__all__ if not any(hasattr(h, n) for h in homes)]
    assert not missing, f"{old}: no home in {HOMES[old]} for {missing}"


def _close(a: Any, b: Any) -> bool:
    """Equal, with floats compared to 1e-12 and containers element-wise."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    return bool(a == b)


OBS = [True, False, True, True, False, False, True, False, True, True, False, True]
FCT = [0.81, 0.22, 0.64, 0.9, 0.35, 0.12, 0.55, 0.48, 0.77, 0.69, 0.3, 0.6]


def test_scores_match() -> None:
    from honesty_stats.forecast import score as new

    from llm_ports.forecast import score as old

    assert _close(old.brier_score(True, 0.7), new.brier_score(True, 0.7))
    assert _close(old.log_score(False, 0.2), new.log_score(False, 0.2))
    o, n = old.score(OBS, FCT), new.score(OBS, FCT)
    fields = ("n", "mean_p", "hit_rate", "brier_score", "log_score", "brier_skill_score")
    assert _close([getattr(o, f) for f in fields], [getattr(n, f) for f in fields])
    assert _close(old.ece(old.reliability(OBS, FCT, bins=4)), new.ece(new.reliability(OBS, FCT, bins=4)))


def test_agreement_and_fdr_match() -> None:
    from honesty_stats import agreement, multitest

    from llm_ports.learn import stats

    pairs = [("yes", "yes"), ("no", "no"), ("yes", "no"), ("yes", "yes"), ("no", "no"), ("no", "yes")]
    assert _close(stats.cohen_kappa(pairs), agreement.cohen_kappa(pairs))
    assert _close(stats.gwet_ac1(pairs), agreement.gwet_ac1(pairs))
    assert _close(stats.kappa_ci(pairs), agreement.kappa_ci(pairs))
    pvals = [0.001, 0.04, None, 0.2, 0.011, 0.6]
    for dependent in (True, False):
        assert stats.bh_fdr(pvals, 0.1, dependent=dependent) == multitest.bh_fdr(pvals, 0.1, dependent=dependent)


def test_gate_verdicts_match() -> None:
    from learn_kit import gate as new

    from llm_ports.learn import gate as old

    for g in (old, new):
        assert callable(g.decide)
    for unevaluated in ("fail", "insufficient"):
        verdicts = [
            g.decide(
                "demo",
                [
                    g.at_least("n", 40, 30, role="floor"),
                    g.at_most("err", 0.2, 0.25),
                    g.equals("mode", "a", "a"),
                    g.check("veto_x", None, role="veto"),
                ],
                subject="s1",
                unevaluated=unevaluated,  # type: ignore[arg-type]
            ).as_dict()
            for g in (old, new)
        ]
        assert verdicts[0] == verdicts[1]


def test_calibrators_match() -> None:
    from learn_kit.forecast import HedgeMap as NewHedge
    from learn_kit.forecast import PlattCalibrator as NewPlatt

    from llm_ports.forecast import HedgeMap as OldHedge
    from llm_ports.forecast import PlattCalibrator as OldPlatt

    xs = FCT * 3
    ys = OBS * 3
    assert _close(OldPlatt().fit(xs, ys).predict_proba(FCT), NewPlatt().fit(xs, ys).predict_proba(FCT))
    hx = [("a", "likely"), ("a", "certain"), ("b", "likely"), ("b", "maybe")] * 6
    hy = [True, True, False, True, False, True] * 4
    assert _close(OldHedge().fit(hx, hy).predict_proba(hx[:4]), NewHedge().fit(hx, hy).predict_proba(hx[:4]))


def test_pools_match() -> None:
    from learn_kit.forecast import BestVoice as NewBest
    from learn_kit.forecast import LogitPool as NewPool
    from learn_kit.forecast import PriorPool as NewPrior

    from llm_ports.forecast import BestVoice as OldBest
    from llm_ports.forecast import LogitPool as OldPool
    from llm_ports.forecast import PriorPool as OldPrior

    x = {"a": 0.7, "b": 0.4, "prior": 0.55}
    w = {"a": 2.0, "b": 0.5}
    assert _close(OldPool(w, 1.3).predict_proba_one(x), NewPool(w, 1.3).predict_proba_one(x))
    old = OldPrior(OldPool(w), shrink=0.4, alpha=1.2)
    new = NewPrior(NewPool(w), shrink=0.4, alpha=1.2)
    assert _close(old.predict_proba_one(x), new.predict_proba_one(x))
    best = (OldBest(min_n=2), NewBest(min_n=2))
    for y in (True, False, True):
        for b in best:
            b.learn_one(x, y)
    assert _close(best[0].predict_proba_one(x), best[1].predict_proba_one(x))
