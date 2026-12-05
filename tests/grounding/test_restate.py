"""`grounding.quotes` restatements: a text written from a source must not copy it (golden + re-ask)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llm_ports.call import verified
from llm_ports.grounding import quotes
from llm_ports.testing import Reply, StubGenerator
from tests.conftest import Role

GOLDEN: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "restate" / "golden.json").read_text(encoding="utf-8")
)
LIMIT = quotes.OverlapLimit(**GOLDEN["limit"])
SOURCES: list[str] = GOLDEN["sources"]
ROLE = Role("test.restate", tier="local")


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=[c["id"] for c in GOLDEN["cases"]])
def test_golden_overlap_is_pinned(case: dict[str, Any]) -> None:
    got = quotes.overlap(case["text"], SOURCES, n=LIMIT.n)
    assert (got.words, round(got.share, 4), got.run, got.source) == (
        case["words"],
        case["share"],
        case["run"],
        case["source"],
    )
    assert got.within(LIMIT) is case["ok"]


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=[c["id"] for c in GOLDEN["cases"]])
def test_golden_problems_are_empty_exactly_when_within(case: dict[str, Any]) -> None:
    problems = quotes.restate_problems(case["text"], SOURCES, LIMIT)
    assert (problems == []) is case["ok"]


def test_the_bounds_are_inclusive() -> None:
    by_id = {c["id"]: c for c in GOLDEN["cases"]}
    assert by_id["run_at_the_bound"]["run"] == LIMIT.max_run and by_id["run_at_the_bound"]["ok"]
    assert by_id["run_one_past_the_bound"]["run"] == LIMIT.max_run + 1
    assert not by_id["run_one_past_the_bound"]["ok"]


def test_a_problem_names_the_counts_and_never_quotes_the_source() -> None:
    text = GOLDEN["cases"][0]["text"]
    problems = quotes.restate_problems(text, SOURCES, LIMIT, path="body")
    assert [p.path for p in problems] == ["body", "body"]
    said = " ".join(f"{p.reason} {p.detail}" for p in problems)
    assert "24 words in a row from source 0, at most 8" in said
    assert "starter" not in said and "flour" not in said


def test_a_figure_is_a_fact_not_wording() -> None:
    assert quotes.words("Bake at 250, then 25.5 more; 3rd rack") == ["bake", "at", "then", "more", "rack"]


def test_no_text_or_no_source_shares_nothing() -> None:
    assert quotes.overlap(None, SOURCES, n=4) == quotes.Overlap(words=0, share=0.0, run=0, source=None)
    assert quotes.overlap("some words here now", [], n=4).run == 0
    assert quotes.overlap("some words here now", [None, ""], n=4).source is None


def test_a_frequent_word_in_a_long_source_is_still_matched() -> None:
    # difflib's autojunk would treat a word in over 1% of a 200+ item sequence as junk.
    long_source = " ".join(["the cat sat"] * 120)
    assert quotes.overlap("the cat sat the cat sat", [long_source], n=3).run == 6


@pytest.mark.parametrize(
    ("limit", "want"),
    [
        (quotes.OverlapLimit(n=4, max_share=0.25, max_run=8), []),
        (quotes.OverlapLimit(n=1, max_share=0.25, max_run=8), ["n must be at least 2, got 1"]),
        (quotes.OverlapLimit(n=4, max_share=1.5, max_run=8), ["max_share must be within 0..1, got 1.5"]),
        (quotes.OverlapLimit(n=4, max_share=0.2, max_run=0), ["max_run must be at least 1, got 0"]),
    ],
)
def test_limit_problems(limit: quotes.OverlapLimit, want: list[str]) -> None:
    assert limit.problems() == want


async def test_a_copy_is_reasked_and_a_restatement_ships() -> None:
    by_id = {c["id"]: c["text"] for c in GOLDEN["cases"]}
    gen = StubGenerator([Reply.ok(by_id["verbatim"]), Reply.ok(by_id["own_words"])])
    check = quotes.restate_check(SOURCES, LIMIT, text_of=lambda s: s)
    got = await verified(ROLE, prompt="restate it", output=str, check=check, generator=gen)
    assert got.verdict == "verified" and got.value == by_id["own_words"] and got.attempts == 2
    assert len(gen.reasks) == 1 and "restate it in your own words" in gen.reasks[0]


async def test_a_copy_that_persists_is_rejected_never_shipped() -> None:
    by_id = {c["id"]: c["text"] for c in GOLDEN["cases"]}
    gen = StubGenerator([Reply.ok(by_id["verbatim"]), Reply.ok(by_id["one_word_swapped"])])
    check = quotes.restate_check(SOURCES, LIMIT, text_of=lambda s: s)
    got = await verified(ROLE, prompt="restate it", output=str, check=check, generator=gen)
    assert got.verdict == "rejected" and got.value is None
    assert got.reason is not None and "17 words in a row" in got.reason


def test_the_share_bound_is_inclusive() -> None:
    by_id = {c["id"]: c for c in GOLDEN["cases"]}
    assert by_id["share_at_the_bound"]["share"] == LIMIT.max_share and by_id["share_at_the_bound"]["ok"]
    assert by_id["share_past_the_bound"]["share"] > LIMIT.max_share
    assert by_id["share_past_the_bound"]["run"] <= LIMIT.max_run and not by_id["share_past_the_bound"]["ok"]


@pytest.mark.parametrize(
    "limit",
    [
        quotes.OverlapLimit(n=4, max_share=float("nan"), max_run=100),
        quotes.OverlapLimit(n=4, max_share=2.0, max_run=100),
        quotes.OverlapLimit(n=1, max_share=0.1, max_run=100),
    ],
)
def test_an_unusable_limit_is_a_problem_never_a_pass(limit: quotes.OverlapLimit) -> None:
    got = quotes.restate_problems(GOLDEN["cases"][0]["text"], SOURCES, limit)
    assert len(got) == 1 and "unusable" in got[0].reason
    assert quotes.restate_problems("entirely fresh wording here", SOURCES, limit) == got
