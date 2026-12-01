"""rag.retrieve.HybridRetriever: embed, fuse the legs into a wide pool, rerank to k, degrade never die."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import pytest

from llm_ports.ports import Chunk, Embedded, Reranked, Retriever
from llm_ports.rag.fuse import RerankWatch
from llm_ports.rag.retrieve import HybridRetriever, chunk_text
from llm_ports.testing import StubEmbedder, StubReranker
from llm_ports.testing.conformance import check_retriever

DOCS = [
    Chunk(id="d1", text="orders ship from the nearest warehouse", title="shipping"),
    Chunk(id="d2", text="a refund posts within five business days", title="refunds", as_of=date(2026, 1, 5)),
    Chunk(id="d3", text="return any item within thirty days", title="returns"),
    Chunk(id="d4", text="a duplicate charge is reversed automatically", title="billing"),
]


class Legs:
    """A store with a vector leg (needs the vector, returns DOCS in order) and a keyword leg."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self, q: str, vector: Sequence[float] | None, *, pool: int, date_from: date | None, date_to: date | None
    ) -> list[list[Chunk]]:
        self.calls.append({"q": q, "vector": vector, "pool": pool, "date_from": date_from, "date_to": date_to})
        vec = DOCS[:pool] if vector is not None else []
        words = set(q.lower().split())
        kw = [c for c in DOCS if words & set(c.text.split())][:pool]
        return [vec, kw]


class _BadEmbedder:
    stamp = "bad@1"

    def __init__(self, *, raises: bool = False, vectors: int = 1) -> None:
        self.raises, self.n = raises, vectors

    async def embed(self, texts: Sequence[str], *, input_type: str = "document") -> Embedded:
        if self.raises:
            raise RuntimeError("socket closed")
        return Embedded(vectors=((0.1,),) * self.n, outcome="ok", stamp=self.stamp)


def _events() -> tuple[list[tuple[int, str, Mapping[str, Any]]], Any]:
    seen: list[tuple[int, str, Mapping[str, Any]]] = []
    return seen, lambda lvl, ev, f: seen.append((lvl, ev, f))


async def test_it_is_a_retriever_and_passes_the_conformance_check() -> None:
    names = await check_retriever(lambda: HybridRetriever(StubEmbedder(), Legs(), StubReranker()))
    assert "at_most_k" in names
    assert isinstance(HybridRetriever(None, Legs()), Retriever)


async def test_a_blank_query_calls_nothing() -> None:
    store, emb, rr = Legs(), StubEmbedder(), StubReranker()
    got = await HybridRetriever(emb, store, rr).retrieve("   ")
    assert got.chunks == () and store.calls == [] and emb.calls == [] and rr.calls == []
    assert (await HybridRetriever(emb, store, rr).retrieve("refund", k=0)).chunks == ()


async def test_the_pool_is_wider_than_k_and_the_reranker_lifts_a_mid_pool_chunk() -> None:
    store, emb, rr = Legs(), StubEmbedder(), StubReranker()
    got = await HybridRetriever(emb, store, rr, pool=4).retrieve("refund five days", k=1)
    assert store.calls[0]["pool"] == 4 and store.calls[0]["vector"] is not None
    assert emb.calls == [(("refund five days",), "query")]
    assert len(rr.calls[0][1]) == 4, "the reranker reads the whole fused pool"
    assert [c.id for c in got.chunks] == ["d2"] and got.pool == 4
    assert got.embedded == "ok" and got.rerank is not None and got.rerank.reranked
    assert got.chunks[0].score == got.rerank.scores[0], "the score is the order that stood"


async def test_without_a_reranker_the_legs_still_fill_the_pool_and_the_fused_order_stands() -> None:
    store = Legs()
    got = await HybridRetriever(StubEmbedder(), store, pool=3).retrieve("refund", k=2)
    assert store.calls[0]["pool"] == 3 and got.rerank is None and got.pool == 3
    assert [c.id for c in got.chunks] == ["d2", "d1"], "found by both legs first, then the vector leg's top"


async def test_a_failed_embedding_still_answers_from_the_keyword_leg() -> None:
    seen, hook = _events()
    store = Legs()
    r = HybridRetriever(StubEmbedder(fail="unavailable"), store, on_event=hook)
    got = await r.retrieve("refund", k=3)
    assert store.calls[0]["vector"] is None
    assert [c.id for c in got.chunks] == ["d2"] and got.embedded == "unavailable"
    assert [e[1] for e in seen] == ["rag_embed_fallback"] and seen[0][0] == logging.WARNING
    assert r.embed_counts == {"unavailable": 1}


async def test_a_raising_or_miscounting_embedder_is_a_named_fallback() -> None:
    raised = await HybridRetriever(_BadEmbedder(raises=True), Legs()).retrieve("refund")
    assert raised.embedded == "request_fault" and "socket closed" in (raised.embed_reason or "")
    two = await HybridRetriever(_BadEmbedder(vectors=2), Legs()).retrieve("refund")
    assert two.embedded == "invalid" and "2 vectors" in (two.embed_reason or "")


async def test_no_embedder_sends_no_vector_and_reports_none() -> None:
    store = Legs()
    got = await HybridRetriever(None, store).retrieve("refund")
    assert store.calls[0]["vector"] is None and got.embedded is None


async def test_a_dark_reranker_keeps_the_fused_order_and_the_shared_watch_counts_it() -> None:
    watch = RerankWatch(lambda *_: None)
    for _ in range(2):  # a retriever built per request, one watch across them
        r = HybridRetriever(StubEmbedder(), Legs(), StubReranker(fail="unavailable"), watch=watch)
        got = await r.retrieve("refund", k=2)
        assert [c.id for c in got.chunks] == ["d2", "d1"]
        assert got.rerank is not None and got.rerank.fallback == "failed"
    assert watch.counts["failed"] == 2 and r.watch is watch


async def test_a_degenerate_reranker_keeps_the_fused_order() -> None:
    class Flat:
        async def rerank(self, query: str, documents: Sequence[str]) -> Reranked:
            return Reranked(scores=(0.5,) * len(documents), outcome="ok")

    got = await HybridRetriever(StubEmbedder(), Legs(), Flat()).retrieve("refund", k=2)
    assert got.rerank is not None and got.rerank.fallback == "degenerate"
    assert [c.id for c in got.chunks] == ["d2", "d1"]


async def test_dates_reach_the_store_and_search_is_the_port_view() -> None:
    store = Legs()
    r = HybridRetriever(StubEmbedder(), store, pool=1)
    chunks = await r.search("refund", k=1, date_from=date(2026, 1, 1), date_to=date(2026, 2, 1))
    assert [c.id for c in chunks] == ["d1"], "a one-wide pool ties the legs' tops; the first leg's wins"
    assert store.calls[0]["date_from"] == date(2026, 1, 1) and store.calls[0]["date_to"] == date(2026, 2, 1)


async def test_an_empty_store_skips_the_rerank() -> None:
    async def empty(q: str, vector: Sequence[float] | None, **_: Any) -> list[list[Chunk]]:
        return [[], []]

    rr = StubReranker()
    got = await HybridRetriever(StubEmbedder(), empty, rr).retrieve("refund")
    assert got.chunks == () and got.rerank is None and rr.calls == []


async def test_a_store_failure_propagates() -> None:
    async def broken(q: str, vector: Sequence[float] | None, **_: Any) -> list[list[Chunk]]:
        raise ConnectionError("db down")

    with pytest.raises(ConnectionError):
        await HybridRetriever(StubEmbedder(), broken).search("refund")


def test_chunk_text_puts_title_and_date_before_the_text() -> None:
    assert chunk_text(DOCS[1]) == "refunds (2026-01-05): a refund posts within five business days"
    assert chunk_text(DOCS[0]) == "shipping: orders ship from the nearest warehouse"
    assert chunk_text(Chunk(id="x", text="bare")) == "bare"
    assert chunk_text(Chunk(id="x", text="dated", as_of=date(2026, 3, 1))) == "(2026-03-01): dated"
