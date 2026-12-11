"""calibration: judge agreement (kappa, AC1), seeded-bad replies, and the both-direction verdict."""

from __future__ import annotations

import json

from llm_ports.evals import calibration as cal
from llm_ports.learn.examples import Agreement


class TestAgreement:
    def test_perfect_agreement_is_one(self) -> None:
        assert cal.cohen_kappa([("yes", "yes"), ("no", "no"), ("yes", "yes"), ("no", "no")]) == 1.0

    def test_chance_level_agreement_is_zero(self) -> None:
        k = cal.cohen_kappa([("yes", "yes"), ("yes", "no"), ("no", "yes"), ("no", "no")])
        assert k is not None and abs(k) < 1e-9

    def test_a_lopsided_base_rate_deflates_raw_agreement(self) -> None:
        k = cal.cohen_kappa([("yes", "yes")] * 9 + [("yes", "no")])
        assert k is not None and k < 0.5, "raw agreement is 0.9; kappa corrects for the one-sided marginals"

    def test_an_undefined_kappa_is_none_never_a_number(self) -> None:
        assert cal.cohen_kappa([]) is None
        assert cal.cohen_kappa([("yes", "yes")]) is None
        assert cal.cohen_kappa([("yes", "yes"), ("yes", "yes")]) is None, "chance agreement 1.0"

    def test_ac1_stays_defined_where_kappa_degenerates(self) -> None:
        assert (cal.gwet_ac1([("yes", "yes")] * 9 + [("yes", "no")]) or 0) > 0.8
        assert cal.gwet_ac1([("yes", "yes")] * 5) == 1.0
        assert cal.cohen_kappa([("yes", "yes")] * 5) is None
        assert cal.gwet_ac1([("yes", "no")]) is None, "under two pairs"


class TestSeeds:
    def test_the_placeholder_seed_blanks_every_string_and_a_prose_reply(self) -> None:
        reply = json.dumps({"kind": "chart", "levels": ["410 support"], "n": 3, "ok": True})
        got = cal.seed_placeholder(reply)
        assert got is not None and json.loads(got) == {"kind": "TBD", "levels": ["TBD"], "n": 3, "ok": True}
        assert cal.seed_placeholder("A prose note.") == "TBD"
        assert cal.seed_placeholder("A prose note.", "N/A") == "N/A"
        assert cal.seed_placeholder(json.dumps({"n": 1})) is None, "nothing to blank is not a seeded case"

    def test_the_figure_seed_lands_on_the_longest_free_text_field(self) -> None:
        reply = json.dumps({"kind": "chart", "summary": "Price holds the range.", "note": "short one"})
        got = cal.seed_figure(reply)
        assert got is not None
        parsed = json.loads(got)
        assert parsed["summary"] == "Price holds the range." + cal.FIGURE and parsed["kind"] == "chart"
        assert cal.seed_figure("Prose.") == "Prose." + cal.FIGURE
        assert cal.seed_figure(json.dumps({"kind": "chart"})) is None, "an enum is not free text"
        assert cal.seed_figure(json.dumps([1, 2])) is None


def _r(role: str, kind: str, after: str) -> dict[str, str]:
    return {"role": role, "kind": kind, "after": after}


class TestTallyAndVerdict:
    def test_tally_counts_both_directions_and_a_could_not_run_is_no_catch(self) -> None:
        rows = [
            {"role": "r", "kind": "good", "before": "fail", "after": "pass", "held_out": True},
            {"role": "r", "kind": "good", "before": "fail", "after": "could_not_run", "held_out": True},
            {"role": "r", "kind": "tbd", "after": "fail"},
            {"role": "r", "kind": "figure", "after": "could_not_run"},
        ]
        t = cal.tally(rows)["r"]
        assert (t["n"], t["before_pass"], t["after_pass"], t["after_could_not_run"]) == (2, 0, 1, 1)
        assert (t["tbd_n"], t["tbd_fail"], t["figure_n"], t["figure_fail"]) == (1, 1, 1, 0)

    def test_an_all_could_not_run_replay_is_blind_not_a_measurement(self) -> None:
        assert cal.verdict([])[0] == cal.BLIND
        code, why = cal.verdict([_r("a", "good", "could_not_run"), _r("a", "tbd", "could_not_run")])
        assert code == cal.BLIND and "BLIND: 2/2" in why
        one_dark = [_r("a", "good", "pass"), _r("a", "tbd", "fail"), _r("b", "good", "could_not_run")]
        code, why = cal.verdict(one_dark)
        assert code == cal.BLIND and why.endswith("b (good)")

    def test_an_unmeasured_seeded_bad_direction_is_blind_not_calibrated(self) -> None:
        cnr_bad = [_r("a", "good", "pass"), _r("a", "tbd", "could_not_run"), _r("a", "figure", "could_not_run")]
        code, why = cal.verdict(cnr_bad)
        assert code == cal.BLIND and why.endswith("a (seeded-bad)")
        assert cal.verdict([_r("a", "good", "pass")])[0] == cal.BLIND, "nothing seeded proves one direction"

    def test_both_directions_decide_the_exit(self) -> None:
        good = [
            _r("a", "good", "pass"),
            _r("a", "good", "could_not_run"),
            _r("a", "tbd", "fail"),
            _r("a", "figure", "fail"),
        ]
        code, why = cal.verdict(good)
        assert code == cal.CALIBRATED and "1/4 could_not_run" in why
        leaky = [*good[:2], _r("a", "tbd", "pass")]
        assert cal.verdict(leaky)[0] == cal.FINDING, "a seeded-bad reply that passed: the judge passes everything"
        harsh = [_r("a", "good", "fail"), _r("a", "good", "pass"), _r("a", "tbd", "fail")]
        assert cal.verdict(harsh, floor=0.5)[0] == cal.CALIBRATED
        code, why = cal.verdict(harsh, floor=0.75)
        assert code == cal.FINDING and "a 0.50" in why


def _pairs(tp: int, fn: int, fp: int, tn: int) -> list[tuple[str, str]]:
    """(judge, human): tp judge pass + human good, fn judge fail + human good, ..."""
    return [("yes", "yes")] * tp + [("no", "yes")] * fn + [("yes", "no")] * fp + [("no", "no")] * tn


_CLEAN = [_r("x", "good", "pass"), _r("x", "tbd", "fail")]


class TestTrust:
    def test_no_pairs_is_untrusted_never_an_error(self) -> None:
        t = cal.trust([], replay=_CLEAN)
        assert not t.trusted and t.agreement.n == 0 and "0 human-labelled" in t.why

    def test_agreeing_judge_with_a_calibrated_replay_is_trusted(self) -> None:
        t = cal.trust(_pairs(12, 1, 1, 10), replay=_CLEAN)
        assert t.trusted and t.seeded == cal.CALIBRATED and t.false_fail == 1 and t.human_good == 13
        assert "seeded-bad all caught" in t.why

    def test_a_judge_that_fails_good_replies_is_not_trusted(self) -> None:
        # The measured box judge: failed 11 of 14 human-good replies.
        t = cal.trust(_pairs(3, 11, 0, 6), replay=_CLEAN)
        assert not t.trusted and "failed 11/14" in t.why

    def test_a_seeded_bad_pass_vetoes_agreement(self) -> None:
        t = cal.trust(_pairs(12, 0, 0, 10), replay=[_r("x", "good", "pass"), _r("x", "tbd", "pass")])
        assert not t.trusted and t.seeded == cal.FINDING and t.why.startswith("seeded-bad")

    def test_a_malformed_replay_row_is_blind_never_an_error(self) -> None:
        t = cal.trust(_pairs(12, 0, 0, 10), replay=[{"role": "x"}])
        assert not t.trusted and t.seeded == cal.BLIND and "replay unreadable (KeyError" in t.why

    def test_a_missing_replay_is_untrusted_unless_not_required(self) -> None:
        assert not cal.trust(_pairs(12, 0, 0, 10)).trusted
        assert cal.trust(_pairs(12, 0, 0, 10), require_seeded=False).trusted

    def test_the_low_bound_is_stricter_than_the_point(self) -> None:
        p = _pairs(9, 2, 1, 8)
        assert cal.trust(p, replay=_CLEAN, min_kappa=0.6).trusted
        assert not cal.trust(p, replay=_CLEAN, min_kappa=0.6, bound="low").trusted

    def test_two_floors_need_the_point_and_the_low_end(self) -> None:
        p = _pairs(9, 2, 1, 8)  # the point clears 0.6, the interval's low end does not reach 0.4
        a = cal.Agreement.of(p)
        assert a.kappa is not None and a.kappa >= 0.6 and a.kappa_low is not None and a.kappa_low < 0.4
        t = cal.trust(p, replay=_CLEAN, min_kappa=0.6, min_kappa_low=0.4)
        assert not t.trusted and "(low)" in t.why and "under 0.4" in t.why
        assert cal.trust(p, replay=_CLEAN, min_kappa=0.6, min_kappa_low=a.kappa_low).trusted

    def test_the_point_floor_is_read_first(self) -> None:
        t = cal.trust(_pairs(3, 11, 0, 6), replay=_CLEAN, min_kappa=0.6, min_kappa_low=0.0)
        assert not t.trusted and "(point)" in t.why

    def test_trust_and_floors_agree(self) -> None:
        for pairs in (_pairs(9, 2, 1, 8), _pairs(12, 1, 1, 10), _pairs(3, 11, 0, 6), _pairs(25, 0, 0, 0), []):
            f = cal.Floors(min_labelled=20, min_kappa=0.6, min_kappa_low=0.4)
            t = cal.trust(pairs, replay=_CLEAN, min_labelled=20, min_kappa=0.6, min_kappa_low=0.4)
            assert t.trusted == f.clears(cal.Agreement.of(pairs)), pairs

    def test_one_sided_labels_never_clear_the_floor(self) -> None:
        t = cal.trust(_pairs(25, 0, 0, 0), replay=_CLEAN)
        assert not t.trusted and "undefined" in t.why


class TestFloors:
    def test_every_floor_is_read_in_order(self) -> None:
        a = cal.Agreement(n=30, agree=0.9, kappa=0.7, ac1=0.8, kappa_low=0.35, kappa_high=0.9)
        r = cal.Floors(min_labelled=20, min_kappa=0.6, min_kappa_low=0.4).readings(a)
        assert [(x.name, x.met) for x in r] == [("n", True), ("kappa", True), ("kappa_low", False)]
        assert not cal.Floors(20, 0.6, 0.4).clears(a) and cal.Floors(20, 0.6).clears(a)

    def test_an_undefined_statistic_never_clears(self) -> None:
        a = cal.Agreement(n=30, agree=1.0, kappa=None, ac1=None)
        assert not cal.Floors(20, 0.0).clears(a)
        assert not cal.Floors(20, 0.0, 0.0).clears(cal.Agreement(n=30, agree=0.9, kappa=0.7, ac1=0.8))

    def test_too_few_pairs_never_clear(self) -> None:
        a = cal.Agreement(n=19, agree=1.0, kappa=1.0, ac1=1.0, kappa_low=0.9, kappa_high=1.0)
        assert [x.met for x in cal.Floors(20, 0.6, 0.4).readings(a)] == [False, True, True]


class TestStanding:
    FLOORS = cal.Floors(20, 0.6, 0.4)

    def test_every_floor_met_clears(self) -> None:
        a = cal.Agreement(n=40, agree=0.9, kappa=0.8, ac1=0.8, kappa_low=0.6, kappa_high=0.95)
        assert self.FLOORS.standing(a) == "clears" and self.FLOORS.clears(a)

    def test_an_interval_ending_under_the_floor_is_ruled_out(self) -> None:
        # 54 pairs at 0.11 [-0.02, 0.24]: the sample is read, and it excludes 0.6.
        a = cal.Agreement(n=54, agree=0.5, kappa=0.11, ac1=0.1, kappa_low=-0.02, kappa_high=0.24)
        assert self.FLOORS.standing(a) == "ruled_out"

    def test_an_interval_that_still_reaches_the_floor_is_open(self) -> None:
        a = cal.Agreement(n=30, agree=0.7, kappa=0.45, ac1=0.5, kappa_low=0.2, kappa_high=0.7)
        assert self.FLOORS.standing(a) == "open"

    def test_too_few_pairs_are_open_whatever_the_interval(self) -> None:
        a = cal.Agreement(n=19, agree=0.5, kappa=0.1, ac1=0.1, kappa_low=-0.1, kappa_high=0.3)
        assert self.FLOORS.standing(a) == "open"

    def test_an_undefined_interval_is_never_ruled_out(self) -> None:
        assert self.FLOORS.standing(cal.Agreement(n=40, agree=1.0, kappa=None, ac1=None)) == "open"

    def test_the_upper_end_at_the_floor_is_open(self) -> None:
        a = cal.Agreement(n=40, agree=0.6, kappa=0.4, ac1=0.4, kappa_low=0.2, kappa_high=0.6)
        assert self.FLOORS.standing(a) == "open"


class TestReferenceNoun:
    def test_the_line_names_the_reference_it_was_given(self) -> None:
        few = cal.trust([("yes", "yes")], require_seeded=False, reference="reference")
        assert "1 reference-labelled replies" in few.why and "human" not in few.why
        pairs = [("no", "yes")] * 15 + [("yes", "yes")] * 5 + [("no", "no")] * 10
        low = cal.trust(pairs, require_seeded=False, reference="reference")
        assert not low.trusted and "15/20 reference-good replies" in low.why and "human" not in low.why

    def test_the_default_is_a_human(self) -> None:
        assert "0 human-labelled" in cal.trust([], require_seeded=False).why


class TestPool:
    def test_pairs_are_pooled_in_order_and_each_reference_keeps_its_share(self) -> None:
        p = cal.pool([("human", [("yes", "yes"), ("no", "yes")]), ("grader(m)", [("no", "no")])])
        assert p.pairs == (("yes", "yes"), ("no", "yes"), ("no", "no"))
        assert p.sources == (("human", 2), ("grader(m)", 1))
        assert p.said == "human 2, grader(m) 1"

    def test_a_reference_with_no_pairs_is_not_named(self) -> None:
        p = cal.pool([("human", []), ("grader", [("yes", "yes")])])
        assert p.sources == (("grader", 1),)

    def test_a_name_given_twice_is_one_reference(self) -> None:
        p = cal.pool([("human", [("yes", "yes")]), ("grader", [("no", "no")]), ("human", [("no", "yes")])])
        assert p.sources == (("human", 2), ("grader", 1))
        assert sum(n for _, n in p.sources) == len(p.pairs)

    def test_nothing_pooled_says_nothing(self) -> None:
        assert cal.pool([]) == cal.Pool() and cal.pool([]).said == ""

    def test_a_generator_of_pairs_is_read_once(self) -> None:
        p = cal.pool([("human", (pair for pair in [("yes", "yes"), ("no", "no")]))])
        assert p.sources == (("human", 2),) and len(p.pairs) == 2


class TestState:
    FLOORS = cal.Floors(20, 0.6, 0.4)

    @staticmethod
    def _agr(n: int, kappa: float | None, low: float | None, high: float | None) -> Agreement:
        return Agreement(n, None, kappa, None, low, high)

    def test_trusted_is_trusted_whatever_else_is_said(self) -> None:
        a = self._agr(30, 0.8, 0.6, 0.95)
        assert cal.state(True, a, self.FLOORS) == "trusted"
        assert cal.state(True, a, self.FLOORS, measured=cal.STALE) == "trusted"

    def test_too_few_pairs_is_pending(self) -> None:
        assert cal.state(False, self._agr(5, 0.1, -0.5, 0.6), self.FLOORS) == "pending"

    def test_an_interval_that_still_reaches_the_floor_is_pending(self) -> None:
        assert cal.state(False, self._agr(40, 0.5, 0.3, 0.7), self.FLOORS) == "pending"

    def test_enough_pairs_and_an_interval_under_the_floor_is_rejected(self) -> None:
        assert cal.state(False, self._agr(54, 0.11, -0.02, 0.24), self.FLOORS) == "rejected"

    def test_an_undefined_interval_is_never_rejected(self) -> None:
        assert cal.state(False, self._agr(54, None, None, None), self.FLOORS) == "pending"

    def test_no_current_measurement_is_unknown_not_rejected(self) -> None:
        ruled_out = self._agr(54, 0.11, -0.02, 0.24)
        for said in (cal.STALE, cal.NO_MEASUREMENT, cal.UNREADABLE):
            assert cal.state(False, ruled_out, self.FLOORS, measured=said) == "unknown"

    def test_a_current_measurement_is_read_on_its_agreement(self) -> None:
        assert cal.state(False, self._agr(54, 0.11, -0.02, 0.24), self.FLOORS, measured=cal.CURRENT) == "rejected"
        assert cal.state(False, self._agr(40, 0.5, 0.3, 0.7), self.FLOORS, measured=cal.CURRENT) == "pending"

    def test_the_default_floors_are_the_library_defaults(self) -> None:
        a = self._agr(cal.MIN_LABELLED, 0.1, 0.0, cal.MIN_KAPPA - 0.01)
        assert cal.state(False, a) == "rejected"
