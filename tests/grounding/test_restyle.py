"""grounding.restyle: a rephrased line is accepted only when it is still its template."""

from __future__ import annotations

import re

import pytest

from llm_ports.grounding import restyle
from llm_ports.grounding.restyle import Reject, Rules

TEMPLATE = "ACME sits at 181.50, below the 185 ceiling, with 3 days left."


def test_the_template_itself_passes() -> None:
    assert restyle.problem(TEMPLATE, TEMPLATE) is None


def test_a_faithful_rewording_passes() -> None:
    said = "With 3 days left, ACME is at 181.50 and under the 185 ceiling."
    assert restyle.problem(said, TEMPLATE) is None


def test_quotes_around_the_line_are_not_part_of_it() -> None:
    assert restyle.problem(f'  "{TEMPLATE}" ', TEMPLATE) is None
    assert restyle.clean(f' "{TEMPLATE}" ') == TEMPLATE


@pytest.mark.parametrize("empty", ["", "   ", '""', None])
def test_nothing_is_refused_as_empty(empty: object) -> None:
    assert restyle.problem(empty, TEMPLATE) == Reject("empty")


def test_a_number_the_template_lacks_is_refused() -> None:
    got = restyle.problem("ACME sits at 181.50, below the 190 ceiling, with 3 days left.", TEMPLATE)
    assert got is not None and got.kind == "number" and "190" in got.detail


def test_the_same_number_written_differently_passes() -> None:
    assert restyle.problem("ACME sits at 181.5, below the 185.00 ceiling, with 3 days left.", TEMPLATE) is None


def test_a_spelled_number_the_template_lacks_is_refused() -> None:
    got = restyle.problem("ACME sits at 181.50, below the 185 ceiling, with five days left.", TEMPLATE)
    assert got is not None and got.kind == "number"


def test_a_name_the_template_lacks_is_refused() -> None:
    got = restyle.problem("ACME and ZETA sit at 181.50, below the 185 ceiling, with 3 days left.", TEMPLATE)
    assert got == Reject("name", "ZETA")


def test_a_safe_name_is_allowed() -> None:
    rules = Rules(safe_names=frozenset({"UTC"}))
    said = "ACME sits at 181.50 UTC, below the 185 ceiling, with 3 days left."
    assert restyle.problem(said, TEMPLATE, rules) is None
    assert restyle.problem(said, TEMPLATE) == Reject("name", "UTC")


def test_the_name_pattern_is_the_consumers() -> None:
    rules = Rules(names=re.compile(r"\$[A-Z]+"))
    assert restyle.problem("ACME and ZETA at 181.50, under 185, 3 days.", TEMPLATE, rules) is None
    assert restyle.problem("$ZETA at 181.50, under 185, 3 days.", TEMPLATE, rules) == Reject("name", "$ZETA")


def test_two_sentences_are_refused_and_a_decimal_is_not_a_sentence() -> None:
    assert restyle.problem("ACME sits at 181.50. It is below the 185 ceiling.", TEMPLATE) == Reject("sentences")
    assert restyle.problem("ACME sits at 181.50 below 185 with 3 days left", TEMPLATE) is None
    two = Rules(max_sentences=2)
    assert restyle.problem("ACME sits at 181.50. It is below the 185 ceiling.", TEMPLATE, two) is None


def test_a_dropped_claim_is_refused_with_its_names_sorted() -> None:
    def dropped(template: str, said: str) -> list[str]:
        return [word for word in ("ceiling", "below") if word in template and word not in said]

    rules = Rules(dropped=dropped)
    assert restyle.problem(TEMPLATE, TEMPLATE, rules) is None
    got = restyle.problem("ACME sits at 181.50, near 185, with 3 days left.", TEMPLATE, rules)
    assert got == Reject("claim", "below,ceiling")


def test_the_claim_check_sees_the_cleaned_text() -> None:
    seen: list[str] = []

    def dropped(_template: str, said: str) -> list[str]:
        seen.append(said)
        return []

    restyle.problem(f' "{TEMPLATE}" ', TEMPLATE, Rules(dropped=dropped))
    assert seen == [TEMPLATE]


def test_checks_run_in_order_shape_number_name_claim() -> None:
    rules = Rules(dropped=lambda _t, _s: ["x"])
    said = "ZETA sits at 999."
    assert restyle.problem(said, TEMPLATE, rules) == Reject("number", "999")
    assert restyle.problem("ZETA sits at 181.50.", TEMPLATE, rules) == Reject("name", "ZETA")
    assert restyle.problem("ACME sits at 181.50.", TEMPLATE, rules) == Reject("claim", "x")


@pytest.mark.parametrize("n", [1, 100, 320, 321, 600, 2000])
def test_a_restyle_as_long_as_its_template_is_never_too_long(n: int) -> None:
    template = "x" * n
    assert restyle.shape_limit(template) >= n
    assert restyle.problem(template, template) is None


def test_the_limit_has_a_floor_and_grows_past_it() -> None:
    assert restyle.shape_limit("short line") == 320
    assert restyle.shape_limit("x" * 600) == int(600 * 1.35) + 20
    got = restyle.problem("y" * 400, "short line")
    assert got == Reject("too_long", "400>320")


@pytest.mark.parametrize("n", [10, 320, 600, 2000])
def test_the_token_ceiling_admits_every_reply_the_length_limit_does(n: int) -> None:
    template = "x" * n
    rules = Rules()
    assert restyle.token_ceiling(template, 160) * rules.chars_per_token >= restyle.shape_limit(template)


def test_the_token_ceiling_is_never_under_the_callers_floor() -> None:
    assert restyle.token_ceiling("short", 4000) == 4000
    assert restyle.token_ceiling("short") == 320 // 2 + 32


@pytest.mark.parametrize(
    "kwargs",
    [{"slack": 0.9}, {"pad": -1}, {"chars_per_token": 0}, {"token_slack": -1}, {"floor": -1}, {"max_sentences": 0}],
)
def test_rules_that_could_refuse_a_faithful_restyle_are_refused(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Rules(**kwargs)  # type: ignore[arg-type]


def test_a_reject_reads_as_its_kind_and_detail() -> None:
    assert str(Reject("empty")) == "empty"
    assert str(Reject("number", "190")) == "number: 190"
