"""grounding.claims: code lists the comparisons that hold; check judges any claim."""

from __future__ import annotations

import datetime as dt

import pytest

from llm_ports.grounding import claims
from llm_ports.grounding.claims import NONE, TRANSITIONS, Claim, candidates, check, touching, true_claims
from llm_ports.grounding.facts import Fact, FactBook

ASOF = dt.datetime(2026, 1, 5, 15, 0, tzinfo=dt.UTC)


def _book() -> dict[str, Fact]:
    b = FactBook(ASOF)
    b.num("price", "now", "feed", "level", 101.0, str, ASOF)
    b.num("ceiling", "levels", "feed", "level", 110.0, str, ASOF)
    b.num("floor", "levels", "feed", "level", 100.9, str, ASOF)
    b.num("count", "stats", "feed", "number", 7.0, str, ASOF)
    b.cat("mode", "stats", "feed", "calm", ASOF)
    b.stale("other", "no data")
    return b.facts


FACTS = _book()
PREV: dict[str, object] = {"price": 99.0, "ceiling": 110.0, "floor": 100.0, "count": 9.0, "mode": "busy"}


@pytest.mark.parametrize(
    ("claim", "why"),
    [
        (Claim("price", "above", "floor"), None),
        (Claim("price", "below", "ceiling"), None),
        (Claim("price", "near", "floor"), None),
        (Claim("price", "near", "ceiling"), "price is not near ceiling"),
        (Claim("price", "above", "ceiling"), "price is not above ceiling"),
        (Claim("price", "crossed_above", "floor"), None),
        (Claim("price", "crossed_below", "floor"), "price did not crossed below floor since the last note"),
        (Claim("price", "rose"), None),
        (Claim("count", "fell"), None),
        (Claim("count", "rose"), "count did not rose since the last note"),
        (Claim("mode", "flipped"), None),
        (Claim("ceiling", "flipped"), "ceiling did not change"),
        (Claim("missing", "rose"), "unknown subject missing"),
        (Claim("stale:other", "flipped"), "claims a stale fact"),
        (Claim("price", "above", "stale:other"), "claims a stale fact"),
        (Claim("price", "sideways", "floor"), "unknown relation sideways"),
        (Claim("price", "above"), "above needs two numeric facts"),
        (Claim("price", "above", "mode"), "above needs two numeric facts"),
    ],
)
def test_check_judges_every_relation(claim: Claim, why: str | None) -> None:
    assert check(claim, FACTS, PREV) == why


def test_a_mapping_claim_is_judged_like_a_claim() -> None:
    assert check({"subject": "price", "relation": "rose", "object": "none"}, FACTS, PREV) is None
    assert check({"relation": "rose"}, FACTS, PREV) == "unknown subject None"


def test_no_baseline_means_no_transition_holds() -> None:
    for rel in TRANSITIONS:
        obj = "floor" if rel.startswith("crossed") else NONE
        assert check(Claim("price", rel, obj), FACTS, {}) is not None


def test_a_string_or_bool_is_never_a_number() -> None:
    assert check(Claim("price", "rose"), FACTS, {"price": "99"}) is not None
    assert check(Claim("price", "rose"), FACTS, {"price": True}) is not None
    assert check(Claim("price", "rose"), FACTS, {"price": float("nan")}) is not None


def test_crossing_reads_the_object_now_when_it_has_no_baseline() -> None:
    assert check(Claim("price", "crossed_above", "floor"), FACTS, {"price": 99.0}) is None


def test_near_a_zero_object_is_never_near_and_the_fraction_is_the_callers() -> None:
    b = FactBook(ASOF)
    b.num("a", "x", "feed", "number", 0.0, str, ASOF)
    b.num("z", "x", "feed", "number", 0.0, str, ASOF)
    assert check(Claim("a", "near", "z"), b.facts, {}) == "a is not near z"
    assert check(Claim("price", "near", "ceiling"), FACTS, PREV, near_frac=0.1) is None


def test_candidates_offer_only_listed_live_comparisons_then_changes_in_id_order() -> None:
    got = candidates(FACTS, PREV, compare={"price": ["floor", "stale:other", "gone"], "gone": ["floor"]})
    assert got[:5] == [Claim("price", r, "floor") for r in ("above", "below", "near", "crossed_above", "crossed_below")]
    assert got[5:] == [
        Claim("ceiling", "rose"), Claim("ceiling", "fell"),
        Claim("count", "rose"), Claim("count", "fell"),
        Claim("floor", "rose"), Claim("floor", "fell"),
        Claim("mode", "flipped"),
        Claim("price", "rose"), Claim("price", "fell"),
    ]  # fmt: skip
    assert candidates(FACTS, {}, compare={"price": ["floor"]}) == [
        Claim("price", r, "floor") for r in ("above", "below", "near")
    ]
    assert candidates(FACTS, PREV, compare={"stale:other": ["floor"]})[:1] == [Claim("ceiling", "rose")]
    assert candidates(FACTS, {}) == []


def test_true_claims_are_exactly_the_candidates_check_passes() -> None:
    compare = {"price": ["ceiling", "floor"]}
    got = true_claims(FACTS, PREV, compare=compare)
    assert got == [c for c in candidates(FACTS, PREV, compare=compare) if check(c, FACTS, PREV) is None]
    assert Claim("price", "crossed_above", "floor") in got and Claim("count", "fell") in got
    assert all(check(c, FACTS, PREV) is None for c in got)
    assert Claim("price", "near", "ceiling") in true_claims(FACTS, PREV, compare=compare, near_frac=0.1)


def test_a_claim_names_its_ids_and_reads_as_a_line() -> None:
    two, one = Claim("price", "crossed_above", "floor"), Claim("count", "fell")
    assert (two.ids, one.ids) == (("price", "floor"), ("count",))
    assert two.as_dict() == {"subject": "price", "relation": "crossed_above", "object": "floor"}
    assert (two.gloss(), one.gloss()) == ("price crossed above floor", "count fell")
    assert touching([two, one], {"floor"}) == [two]
    assert touching([two, one], frozenset()) == []


def test_the_relation_sets_partition_what_check_knows() -> None:
    assert claims.RELATIONS == claims.NOW_RELATIONS | TRANSITIONS
    assert TRANSITIONS == claims.CROSS_RELATIONS | claims.CHANGE_RELATIONS | {"flipped"}
    assert not claims.NOW_RELATIONS & TRANSITIONS


def test_an_int_too_large_for_a_float_is_no_number_and_nothing_raises() -> None:
    huge = {**PREV, "price": 10**400}
    assert check(Claim("price", "rose"), FACTS, huge) == "price did not rose since the last note"
    assert Claim("price", "rose") not in true_claims(FACTS, huge, compare={"price": ["floor"]})


def test_the_boundaries_are_pinned() -> None:
    b = FactBook(ASOF)
    b.num("a", "x", "feed", "number", 98.0, str, ASOF)
    b.num("o", "x", "feed", "number", 100.0, str, ASOF)
    b.num("e", "x", "feed", "number", 100.2, str, ASOF)
    # a crossing from exactly on the object counts; equal now is neither side
    assert check(Claim("a", "crossed_below", "o"), b.facts, {"a": 100.0, "o": 100.0}) is None
    assert check(Claim("a", "crossed_below", "o"), b.facts, {"a": 99.0, "o": 100.0}) is not None
    assert check(Claim("o", "crossed_above", "a"), b.facts, {"o": 98.0, "a": 98.0}) is None
    assert check(Claim("o", "above", "o"), b.facts, {}) == "o is not above o"
    # near is inclusive at exactly near_frac of the object (values a float holds exactly)
    x = FactBook(ASOF)
    x.num("p", "x", "feed", "number", 1.5, str, ASOF)
    x.num("q", "x", "feed", "number", 1.0, str, ASOF)
    assert check(Claim("p", "near", "q"), x.facts, {}, near_frac=0.5) is None
    assert check(Claim("p", "near", "q"), x.facts, {}, near_frac=0.25) == "p is not near q"
    assert check(Claim("e", "near", "o"), b.facts, {}, near_frac=0.0019) == "e is not near o"


def test_an_id_missing_from_a_baseline_flipped() -> None:
    assert check(Claim("mode", "flipped"), FACTS, {"price": 99.0}) is None
