"""rag.fuse: reciprocal-rank fusion, and a rerank that degrades the order, never the search."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from llm_ports.ports import Chunk, Reranked
from llm_ports.rag.fuse import RRF_K, Reranking, RerankWatch, fuse, reorder, rerank, rrf
from llm_ports.testing import StubReranker

Event = tuple[int, str, Mapping[str, Any]]


def _ok(*scores: float) -> Reranked:
    return Reranked(scores=scores, outcome="ok", model="m")


class _Raises:
    async def rerank(self, query: str, documents: Sequence[str]) -> Reranked:
        raise RuntimeError("wire fell over")


class _Fixed:
    def __init__(self, reply: Reranked) -> None:
        self.reply = reply

    async def rerank(self, query: str, documents: Sequence[str]) -> Reranked:
        return self.reply


def _events() -> tuple[list[Event], RerankWatch]:
    seen: list[Event] = []
    return seen, RerankWatch(lambda lvl, ev, f: seen.append((lvl, ev, f)))


# ---- rrf / fuse ---------------------------------------------------------------------------------


def test_rrf_sums_reciprocal_ranks_across_legs() -> None:
    got = dict(rrf([["a", "b", "c"], ["c", "a"]]))
    assert got["a"] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 2))
    assert got["c"] == pytest.approx(1 / (RRF_K + 3) + 1 / (RRF_K + 1))
    assert got["b"] == pytest.approx(1 / (RRF_K + 2))
    assert [i for i, _ in rrf([["a", "b", "c"], ["c", "a"]])] == ["a", "c", "b"]


def test_rrf_ties_keep_first_seen_order_and_a_repeat_counts_once() -> None:
    assert [i for i, _ in rrf([["x"], ["y"]])] == ["x", "y"]
    assert [i for i, _ in rrf([["y"], ["x"]])] == ["y", "x"]
    once = dict(rrf([["a", "a", "b"]]))
    assert once["a"] == pytest.approx(1 / (RRF_K + 1)) and once["b"] == pytest.approx(1 / (RRF_K + 2))


def test_rrf_edges() -> None:
    assert rrf([]) == [] and rrf([[], []]) == []
    assert dict(rrf([["a"]], k=0))["a"] == 1.0
    with pytest.raises(ValueError, match="k must be"):
        rrf([["a"]], k=-1)


def test_fuse_dedupes_by_id_keeps_the_first_copy_and_scores_by_rrf() -> None:
    vec = [Chunk(id="1", text="one", title="vec"), Chunk(id="2", text="two")]
    kw = [Chunk(id="2", text="two", title="kw"), Chunk(id="3", text="three")]
    got = fuse([vec, kw])
    assert [c.id for c in got] == ["2", "1", "3"]  # found by both legs
    assert got[0].title == "" and got[1].title == "vec"  # the first leg's copy
    assert got[0].score == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert [c.id for c in fuse([vec, kw], limit=1)] == ["2"]
    assert fuse([]) == [] and fuse([vec], limit=0) == []
    with pytest.raises(ValueError, match="limit"):
        fuse([vec], limit=-1)


# ---- reorder (pure) -----------------------------------------------------------------------------


def test_reorder_sorts_by_score_and_cuts_to_k() -> None:
    got = reorder(["a", "b", "c"], _ok(0.1, 0.9, 0.5), 2)
    assert got.items == ("b", "c") and got.scores == (0.9, 0.5)
    assert got.reranked and got.fallback is None and got.reason is None and got.candidates == 3


def test_reorder_reads_raw_negative_logits_by_order_only() -> None:
    got = reorder(["a", "b", "c"], _ok(-10.8, -3.6, -7.0), 3)
    assert got.items == ("b", "c", "a")


def test_reorder_equal_scores_keep_the_incoming_order_when_not_all_equal() -> None:
    assert reorder(["a", "b", "c"], _ok(0.5, 0.9, 0.5), 3).items == ("b", "a", "c")


def test_reorder_falls_back_on_a_failed_reply() -> None:
    got = reorder(["a", "b", "c"], Reranked(scores=(), outcome="unavailable", reason="down"), 2)
    assert got.items == ("a", "b") and got.scores == ()
    assert got.fallback == "failed" and got.reason == "rerank unavailable: down" and not got.reranked


def test_reorder_falls_back_on_a_reply_of_the_wrong_length() -> None:
    got = reorder(["a", "b", "c"], _ok(0.1, 0.2), 3)
    assert got.fallback == "failed" and got.items == ("a", "b", "c") and "2 of 3" in (got.reason or "")


def test_reorder_zero_spread_is_degenerate_whatever_the_magnitude() -> None:
    """MUST FIRE: a broken model scoring every candidate the same keeps the fused order."""
    for value in (0.0, 0.73, -4.2):
        got = reorder(["a", "b", "c"], _ok(value, value, value), 2)
        assert got.fallback == "degenerate" and got.items == ("a", "b"), value
    assert reorder(["a", "b"], _ok(0.5, 0.5 + 1e-7), 2).fallback == "degenerate"
    assert reorder(["a", "b"], _ok(0.5, 0.5 + 1e-7), 2, min_spread=1e-9).reranked


def test_reorder_one_candidate_is_not_degenerate() -> None:
    got = reorder(["a"], _ok(0.3), 5)
    assert got.reranked and got.items == ("a",)


# ---- rerank (one port call) ---------------------------------------------------------------------


async def test_rerank_calls_the_port_once_with_the_text_of_each_item() -> None:
    stub = StubReranker()
    items = [{"t": "shipping times"}, {"t": "refund window"}, {"t": "refund refund"}]
    got = await rerank("refund", items, 2, reranker=stub, text=lambda h: h["t"])
    assert stub.calls == [("refund", ("shipping times", "refund window", "refund refund"))]
    assert got.reranked and items[0] not in got.items


async def test_rerank_no_items_calls_nothing() -> None:
    stub = StubReranker()
    got = await rerank("q", [], 3, reranker=stub, text=str)
    assert got == Reranking(()) and stub.calls == []


async def test_rerank_a_raising_reranker_falls_back_and_names_it() -> None:
    got = await rerank("q", ["a", "b", "c"], 2, reranker=_Raises(), text=str)
    assert got.items == ("a", "b") and got.fallback == "failed"
    assert got.reason == "rerank raised RuntimeError: wire fell over"


async def test_rerank_a_failing_port_falls_back() -> None:
    got = await rerank("q", ["a", "b"], 1, reranker=StubReranker(fail="unavailable"), text=str)
    assert got.items == ("a",) and got.fallback == "failed"


# ---- the watch ----------------------------------------------------------------------------------


async def test_watch_reports_a_failure_streak_once_and_its_end() -> None:
    seen, watch = _events()
    down, up = _Fixed(Reranked(scores=(), outcome="unavailable")), _Fixed(_ok(0.1, 0.9))
    for _ in range(3):
        await rerank("q", ["a", "b"], 2, reranker=down, text=str, watch=watch)
    assert watch.down and [e[1] for e in seen] == ["rag_rerank_fallback"] and seen[0][0] == logging.WARNING
    await rerank("q", ["a", "b"], 2, reranker=up, text=str, watch=watch)
    assert not watch.down
    assert [e[1] for e in seen] == ["rag_rerank_fallback", "rag_rerank_recovered"]
    assert seen[1][2] == {"failed": 3}
    await rerank("q", ["a", "b"], 2, reranker=down, text=str, watch=watch)
    assert [e[1] for e in seen][-1] == "rag_rerank_fallback", "a new streak is reported again"
    assert watch.counts == {"reranked": 1, "failed": 4, "degenerate": 0}


async def test_watch_reports_every_degenerate_reply_at_error() -> None:
    seen, watch = _events()
    flat = _Fixed(_ok(0.2, 0.2))
    for _ in range(2):
        await rerank("q", ["a", "b"], 2, reranker=flat, text=str, watch=watch)
    assert [(e[0], e[1]) for e in seen] == [(logging.ERROR, "rag_rerank_degenerate")] * 2
    assert watch.counts["degenerate"] == 2 and not watch.down


def test_watch_counts_start_at_zero_for_every_key_and_default_to_the_logger(caplog: pytest.LogCaptureFixture) -> None:
    watch = RerankWatch()
    assert watch.counts == {"reranked": 0, "failed": 0, "degenerate": 0}
    with caplog.at_level(logging.WARNING, logger="llm_ports.rag"):
        watch.saw(Reranking(("a",), fallback="failed", reason="x", candidates=1))
    assert "rag_rerank_fallback" in caplog.text
