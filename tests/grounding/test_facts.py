"""`grounding.facts`: citable values with source and time, and the stale marker for a dark source."""

from __future__ import annotations

import datetime as dt

import pytest
from pydantic import ValidationError

from llm_ports.grounding import Fact, FactBook, slots
from llm_ports.grounding.facts import STALE_FAMILY, TEXT_MAX

ASOF = dt.datetime(2026, 1, 5, 15, 0, tzinfo=dt.UTC)


def _two(v: float) -> str:
    return f"{v:,.2f}"


class TestFact:
    def test_an_id_the_slot_grammar_cannot_write_is_refused(self) -> None:
        for bad in ("total2", "Total", "a-b", "", "total\n"):
            with pytest.raises(ValidationError, match="slot id"):
                Fact(id=bad, family="f", source="s", kind="number", value=1.0, rendered="1")

    def test_a_fact_is_frozen(self) -> None:
        f = Fact(id="total", family="f", source="s", kind="number", value=1.0, rendered="1.00")
        with pytest.raises(ValidationError):
            f.rendered = "2"  # type: ignore[misc]  # the assignment under test


class TestFresh:
    def test_inside_the_window_is_fresh_and_writes_nothing(self) -> None:
        book = FactBook(ASOF)
        assert book.fresh_at("orders", ASOF - dt.timedelta(seconds=60), 120)
        assert book.facts == {}

    def test_an_old_input_is_a_stale_marker_with_its_age(self) -> None:
        book = FactBook(ASOF)
        ts = ASOF - dt.timedelta(minutes=30)
        assert not book.fresh_at("orders", ts, 120)
        mark = book.facts["stale:orders"]
        assert (mark.family, mark.source, mark.kind, mark.value) == (STALE_FAMILY, "orders", "text", None)
        assert mark.rendered == "last update 30 min old" and mark.ts == ts

    @pytest.mark.parametrize("ts", [None, "2026-01-05", dt.date(2026, 1, 5)])
    def test_no_time_is_no_data(self, ts: object) -> None:
        book = FactBook(ASOF)
        assert not book.fresh_at("orders", ts, 120)
        assert book.facts["stale:orders"].rendered == "no data"


class TestRecorders:
    def test_num_renders_with_the_callers_format_and_skips_what_is_not_finite(self) -> None:
        book = FactBook(ASOF)
        for fid, v in (("total", "1284.5"), ("nan", float("nan")), ("inf", float("inf")), ("none", None)):
            book.num(fid, "f", "s", "number", v, _two, ASOF)
        assert book.rendered() == {"total": "1,284.50"}
        assert book.facts["total"].value == 1284.5 and book.facts["total"].ts == ASOF

    def test_cat_and_text_skip_empty_and_text_is_collapsed_and_capped(self) -> None:
        book = FactBook(ASOF)
        book.cat("state", "f", "s", "", ASOF)
        book.cat("mode", "f", "s", "open", ASOF)
        book.text("note", "f", "s", "a  b\n c" + "x" * 400, "not a time", url="https://example.com/n")
        assert set(book.facts) == {"mode", "note"}
        note = book.facts["note"]
        assert note.rendered.startswith("a b c") and len(note.rendered) == TEXT_MAX
        assert note.ts is None and note.url == "https://example.com/n"

    def test_the_rendered_map_fills_the_slots_it_names(self) -> None:
        book = FactBook(ASOF)
        book.num("total", "f", "s", "number", 1284.5, _two, ASOF)
        text = "The total is {total}."
        assert slots.problems(text, book.rendered()) == []
        assert slots.fill(text, book.rendered()) == "The total is 1,284.50."


class TestEdges:
    def test_the_window_is_inclusive(self) -> None:
        assert FactBook(ASOF).fresh_at("orders", ASOF - dt.timedelta(seconds=120), 120)

    def test_a_naive_time_against_an_aware_asof_is_no_data_not_a_crash(self) -> None:
        book = FactBook(ASOF)
        assert not book.fresh_at("orders", dt.datetime(2026, 1, 5, 14, 59), 120)
        assert book.facts["stale:orders"].rendered == "no data"
        naive = FactBook(dt.datetime(2026, 1, 5, 15, 0))
        assert naive.fresh_at("orders", dt.datetime(2026, 1, 5, 14, 59), 120)

    def test_a_source_the_slot_grammar_cannot_write_raises_only_when_marked(self) -> None:
        book = FactBook(ASOF)
        assert book.fresh_at("feed2", ASOF, 120)
        with pytest.raises(ValidationError):
            book.fresh_at("feed2", None, 120)

    def test_a_later_add_replaces_and_stale_marks_directly(self) -> None:
        book = FactBook(ASOF)
        book.num("top", "f", "s", "level", 1.0, _two, ASOF)
        book.num("top", "f", "s", "level", 2.0, _two, ASOF)
        book.stale("feed", "paused")
        assert book.facts["top"].kind == "level" and book.rendered() == {"top": "2.00", "stale:feed": "paused"}

    def test_blank_text_and_labels_are_absent(self) -> None:
        book = FactBook(ASOF)
        book.text("note", "f", "s", "  \n ", ASOF)
        book.cat("mode", "f", "s", "   ", ASOF)
        assert book.facts == {}


def _book() -> FactBook:
    book = FactBook(ASOF)
    book.num("price", "px", "feed", "level", 101.25, _two, ASOF)
    book.num("change_pct", "px", "feed", "number", -0.5, _two, ASOF)
    book.num("a:b", "px", "feed", "number", 3.0, _two, ASOF)
    book.cat("trend", "px", "feed", "up", ASOF)
    book.fresh_at("quotes", None, 60)
    return book


def test_names_are_the_numeric_facts_an_op_can_write() -> None:
    assert _book().names() == {"price": 101.25, "change_pct": -0.5}


def test_recheck_over_names_is_recheck_over_the_hand_built_map() -> None:
    from llm_ports.grounding.derive import recheck

    book = _book()
    hand = {"price": 101.25, "change_pct": -0.5}
    for op, shown in (
        ("price * 2 = 101.25 * 2 = 202.5", "202.5"),
        ("price + 1 = 100 + 1 = 101", "101"),
        ("change_pct < 0", None),
    ):
        assert recheck(op, shown, facts=book.names()) == recheck(op, shown, facts=hand)
    assert recheck("price + 1 = 100 + 1 = 101", "101", facts=book.names()).verdict == "breaks"
    assert recheck("price + 1 = 100 + 1 = 101", "101").verdict == "holds"  # the names are what break it
