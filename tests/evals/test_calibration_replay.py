"""evals.calibration replay: score a gold replay, read it as evidence, hold it to the floors."""

from __future__ import annotations

from typing import Any

import pytest

from llm_ports.evals.calibration import (
    COULD_NOT_RUN,
    CURRENT,
    MEASURED,
    NO_MEASUREMENT,
    STALE,
    UNREADABLE,
    Evidence,
    Floors,
    ReplayScore,
    evidence,
    score_replay,
    trust_from_evidence,
)
from llm_ports.learn.examples import Agreement

GOLD = {"a": "pass", "b": "fail", "c": "pass", "d": "fail"}


def test_a_full_replay_is_measured_with_kappa_and_rates() -> None:
    s = score_replay({"a": "pass", "b": "fail", "c": "pass", "d": "pass"}, GOLD)
    assert (s.verdict, s.reason, s.ran, s.missing, s.coverage) == (MEASURED, "", 4, 0, 1.0)
    assert s.agreement == Agreement.of([("yes", "yes"), ("no", "no"), ("yes", "yes"), ("yes", "no")])
    assert (s.gold_pass_recall, s.gold_fail_catch) == (1.0, 0.5)


def test_a_missing_case_is_never_a_kappa_on_a_subset() -> None:
    s = score_replay({"a": "pass", "b": "fail", "c": "pass"}, GOLD)
    assert (s.verdict, s.missing, s.agreement) == (COULD_NOT_RUN, 1, None)
    assert s.reason == "replay incomplete: 1 of 4 case(s) have no verdict yet"


@pytest.mark.parametrize("unanswered", [None, "could_not_run", "error"])
def test_a_case_with_no_verdict_could_not_run_and_is_never_a_fail(unanswered: str | None) -> None:
    s = score_replay({"a": "pass", "b": unanswered, "c": "pass", "d": "fail"}, GOLD)
    assert (s.verdict, s.could_not_run, s.ran) == (COULD_NOT_RUN, 1, 3)
    assert s.reason == "1 of 4 case(s) could not run: no kappa on a subset"
    assert s.gold_fail_catch is None and s.agreement is None


def test_an_abstention_settles_the_case_and_stays_out_of_kappa() -> None:
    s = score_replay({"a": "pass", "b": None, "c": "pass", "d": "fail"}, GOLD, abstained={"b"})
    assert (s.verdict, s.abstained, s.could_not_run, s.ran, s.coverage) == (MEASURED, 1, 0, 3, 0.75)
    assert s.agreement is not None and s.agreement.n == 3
    assert score_replay({"a": "pass", "b": "fail", "c": "pass", "d": "fail"}, GOLD, abstained={"b"}).ran == 4


def test_fewer_than_two_verdicts_is_not_a_measurement_and_extras_are_ignored() -> None:
    s = score_replay({"a": "pass", "b": None, "z": "pass"}, {"a": "pass", "b": "fail"}, abstained={"b"})
    assert (s.verdict, s.reason, s.rows) == (COULD_NOT_RUN, "only 1 case(s) reached a verdict", 2)
    e = score_replay({}, {})
    assert (e.verdict, e.coverage) == (COULD_NOT_RUN, None)


def test_as_dict_holds_reason_or_agreement_never_both() -> None:
    bad = score_replay({}, GOLD).as_dict()
    assert bad["reason"].startswith("replay incomplete") and "kappa" not in bad
    good = score_replay(dict(GOLD), GOLD).as_dict()
    assert "reason" not in good
    assert set(good) >= {"kappa", "kappa_low", "kappa_high", "agree", "ac1", "gold_pass_recall", "abstained_cases"}


def _measured() -> ReplayScore:
    return score_replay(dict(GOLD), GOLD)


@pytest.mark.parametrize("stored", ["score", "dict"])
def test_a_measurement_of_the_current_config_is_current_evidence(stored: str) -> None:
    m: ReplayScore | dict[str, Any] = _measured() if stored == "score" else _measured().as_dict()
    ev = evidence(m, measured_under=("cfg", "model"), current=("cfg", "model"))
    assert ev.state == CURRENT and ev.agreement == _measured().agreement


def test_every_non_current_state_is_reachable_and_carries_no_agreement() -> None:
    m = _measured()
    cases = [
        (evidence(m, measured_under="x", current="x", error="timeout"), UNREADABLE, "could not be read (timeout)"),
        (evidence(m, measured_under="x", current=None), UNREADABLE, "current configuration is unknown"),
        (evidence(None, measured_under=None, current="x"), NO_MEASUREMENT, "no replay score exists yet"),
        (evidence(m, measured_under="old", current="new"), STALE, "not evidence about this one"),
        (evidence(score_replay({}, GOLD), measured_under="x", current="x"), NO_MEASUREMENT, "(could_not_run)"),
    ]
    for ev, state, said in cases:
        assert (ev.state, ev.agreement) == (state, None)
        assert said in ev.why


class _Raises(dict[str, Any]):
    def get(self, key: str, default: Any = None) -> Any:
        raise RuntimeError("broken store")


_FULL: dict[str, Any] = {
    "verdict": "measured",
    "ran": 4,
    "agree": 1.0,
    "kappa": 1.0,
    "ac1": 1.0,
    "kappa_low": 0.5,
    "kappa_high": 1.0,
}


@pytest.mark.parametrize(
    ("malformed", "said"),
    [
        ({}, "no verdict"),
        ({"verdict": 1}, "no verdict"),
        ({"verdict": "measured"}, "ran is None"),
        ({"verdict": "measured", "ran": True}, "ran is True"),
        ({"verdict": "measured", "ran": -1}, "ran is -1"),
        ({"verdict": "measured", "ran": 100}, "agree, kappa, ac1, kappa_low, kappa_high absent"),
        ({**_FULL, "kappa": "0.8"}, "kappa not a number in range"),
        ({**_FULL, "kappa": float("nan"), "agree": True}, "agree, kappa not a number in range"),
        ({**_FULL, "kappa": 5.0, "kappa_low": 4.0}, "kappa, kappa_low not a number in range"),
        ({**_FULL, "agree": 1.5}, "agree not a number in range"),
        ({**_FULL, "kappa_low": 0.9, "kappa_high": 0.2}, "kappa_low above kappa_high"),
        (["measured"], "no verdict"),
        (_Raises(), "could not be read (RuntimeError)"),
    ],
)
def test_a_malformed_score_is_unreadable_never_trusted(malformed: Any, said: str) -> None:
    ev = evidence(malformed, measured_under="x", current="x")
    assert (ev.state, ev.agreement) == (UNREADABLE, None)
    assert said in ev.why
    assert not trust_from_evidence(ev).trusted


def test_a_well_formed_mapping_with_undefined_fields_is_current() -> None:
    undefined = {**_FULL, "kappa": None, "kappa_low": None, "kappa_high": None}
    assert evidence(undefined, measured_under="x", current="x").state == CURRENT
    assert evidence(_FULL, measured_under="x", current="x").state == CURRENT


@pytest.mark.parametrize("unknown", [None, "", (None, "m"), ("", "m"), ["cfg", None], ("cfg", ("m", None))])
def test_an_identity_with_an_unknown_part_is_unknown_even_when_both_match(unknown: object) -> None:
    ev = evidence(_measured(), measured_under=unknown, current=unknown)
    assert (ev.state, ev.why) == (UNREADABLE, "the current configuration is unknown")
    assert not trust_from_evidence(ev, Floors(2, 0.6, 0.4)).trusted


class _Hostile:
    def __eq__(self, other: object) -> bool:
        raise RuntimeError("no compare")

    def __ne__(self, other: object) -> bool:
        raise RuntimeError("no compare")

    def __hash__(self) -> int:
        return 0


class _Ambiguous:
    def __ne__(self, other: object) -> Any:
        return self

    def __bool__(self) -> bool:
        raise ValueError("ambiguous truth value")


class _NoRepr:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


@pytest.mark.parametrize(
    ("under", "now", "said"),
    [
        (_Hostile(), "x", "(RuntimeError)"),
        (_Ambiguous(), "x", "(ValueError)"),
        (_NoRepr(), "x", "(RuntimeError)"),
    ],
)
def test_an_identity_that_raises_is_unreadable_never_a_crash(under: object, now: object, said: str) -> None:
    ev = evidence(_measured(), measured_under=under, current=now)
    assert ev.state == UNREADABLE and said in ev.why


class _Exploding(dict[str, Any]):
    def __getitem__(self, key: str) -> Any:
        raise RuntimeError("broken")


class _BadEq:
    def __eq__(self, other: object) -> bool:
        raise RuntimeError("no eq")

    __hash__ = object.__hash__


def test_score_replay_never_raises_on_a_mapping_that_does() -> None:
    s = score_replay(_Exploding(a="pass"), {"a": "pass"})
    assert (s.verdict, s.reason, s.n_cases, s.coverage) == (COULD_NOT_RUN, "replay unreadable (RuntimeError)", 0, None)
    t = score_replay({"a": _BadEq()}, {"a": "pass"})  # type: ignore[dict-item]  # a verdict whose == raises
    assert (t.verdict, t.reason) == (COULD_NOT_RUN, "replay unreadable (RuntimeError)")


def test_a_measured_score_without_an_agreement_is_unreadable() -> None:
    hollow = ReplayScore(MEASURED, "", 4, 4, 0, 4, 0, 0, 1.0)
    assert evidence(hollow, measured_under="x", current="x").state == UNREADABLE


def test_trust_fails_closed_unless_current_and_clearing_every_floor() -> None:
    stale = trust_from_evidence(Evidence(STALE, "another config"))
    assert not stale.trusted and stale.why.startswith("stale, read untrusted (fail closed)")
    strong = Agreement(40, 0.95, 0.9, 0.9, 0.8, 0.97)
    ok = trust_from_evidence(Evidence(CURRENT, "now", strong), Floors(20, 0.6, 0.4))
    assert ok.trusted and ok.agreement == strong and "40 case(s)" in ok.why
    weak = trust_from_evidence(Evidence(CURRENT, "now", Agreement(40, 0.8, 0.65, 0.6, 0.3, 0.8)), Floors(20, 0.6, 0.4))
    assert not weak.trusted and weak.why.endswith("(kappa_low unmet)")
    few = trust_from_evidence(Evidence(CURRENT, "now", Agreement(5, 1.0, 1.0, 1.0, 0.9, 1.0)))
    assert not few.trusted and "(n unmet)" in few.why
    assert not trust_from_evidence(Evidence(CURRENT, "no agreement")).trusted
