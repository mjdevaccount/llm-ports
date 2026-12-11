"""evals.rubric: a judge and a human answer the same rubric."""

from __future__ import annotations

import pytest

from llm_ports.evals import rubric
from llm_ports.evals.rubric import Abstained, Answers, Rubric

R = Rubric(pool="trade.review", items=("timely", "sized", "parsed"), unpooled=frozenset({"parsed"}))


def row(subject: str, judge: dict[str, object], human: dict[str, object]) -> Answers:
    return Answers(subject, judge, human, measured_by="m1", reference_by="op")


def test_a_pair_exists_only_where_both_sides_decided() -> None:
    rows = [
        row("a", {"timely": "yes", "sized": "unclear", "parsed": "no"}, {"timely": "yes", "sized": "no"}),
        row("b", {"timely": " NO ", "sized": "yes"}, {"timely": "no", "sized": None, "parsed": "no"}),
    ]
    exs, abstained = rubric.examples(R, rows)
    assert {(e.topic, e.subject) for e in exs} == {
        ("trade.review:timely", "a"),
        ("trade.review", "a/timely"),
        ("trade.review:timely", "b"),
        ("trade.review", "b/timely"),
    }
    assert abstained["timely"] == Abstained(0, 0, 2)
    assert abstained["sized"] == Abstained(measured=1, reference=1, same=0)
    assert abstained["parsed"] == Abstained(measured=1, reference=1, same=0)


def test_each_pair_is_two_examples_with_their_source_and_who() -> None:
    exs, _ = rubric.examples(R, [row("a", {"timely": "yes"}, {"timely": "no"})])
    on_item = [(e.value, e.source, e.by) for e in exs if e.topic == "trade.review:timely"]
    assert on_item == [("yes", "judge", "m1"), ("no", "human", "op")]


def test_an_unpooled_item_keeps_its_own_agreement_and_stays_out_of_the_pool() -> None:
    rows = [row(str(i), {"timely": "yes", "parsed": "yes"}, {"timely": "yes", "parsed": "no"}) for i in range(4)]
    got = rubric.measure(R, rows)
    assert got.pooled is not None and got.pooled.n == 4 and got.pooled.agree == 1.0
    parsed = got.items["parsed"]
    assert parsed.pooled is False and parsed.agreement is not None and parsed.agreement.agree == 0.0
    assert got.items["timely"].pooled is True
    assert R.pooled_items == ("timely", "sized")


def test_the_pool_counts_a_row_once_per_pooled_item() -> None:
    rows = [row("a", {"timely": "yes", "sized": "no"}, {"timely": "yes", "sized": "yes"})]
    got = rubric.measure(R, rows)
    assert got.pooled is not None and got.pooled.n == 2 and got.pooled.agree == 0.5


def test_decidable_is_the_share_of_rows_where_both_agree_it_can_be_decided() -> None:
    rows = [
        row("a", {"timely": "yes"}, {"timely": "yes"}),
        row("b", {"timely": "unclear"}, {"timely": "unclear"}),
        row("c", {"timely": "yes"}, {"timely": "unclear"}),
        row("d", {}, {"timely": "no"}),
    ]
    item = rubric.measure(R, rows).items["timely"]
    assert item.decidable == 0.5 and item.abstained == Abstained(measured=2, reference=2, same=2)
    assert item.agreement is not None and item.agreement.n == 1


def test_no_rows_is_no_reading_and_never_a_number() -> None:
    got = rubric.measure(R, [])
    assert got.rows == 0 and got.pooled is None
    assert all(i.agreement is None and i.decidable is None for i in got.items.values())
    assert list(got.items) == ["timely", "sized", "parsed"]


def test_an_item_nobody_decided_has_no_agreement() -> None:
    got = rubric.measure(R, [row("a", {"timely": "yes"}, {"timely": "yes"})])
    assert got.items["sized"].agreement is None and got.items["sized"].abstained == Abstained(1, 1, 1)


def test_the_decided_answers_and_the_positive_one_are_the_rubrics() -> None:
    scale = Rubric(pool="p", items=("x",), decided=("good", "bad"), positive="good")
    rows = [row("a", {"x": "good"}, {"x": "good"}), row("b", {"x": "yes"}, {"x": "bad"})]
    item = rubric.measure(scale, rows).items["x"]
    assert item.agreement is not None and item.agreement.n == 1 and item.abstained.measured == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"items": ()},
        {"items": ("a", "a")},
        {"items": ("a",), "unpooled": frozenset({"b"})},
        {"items": ("a",), "positive": "maybe"},
    ],
)
def test_a_rubric_that_cannot_be_read_is_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Rubric(pool="p", **kwargs)  # type: ignore[arg-type]
