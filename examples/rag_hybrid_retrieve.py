"""Hybrid retrieval: two search legs fused by reciprocal rank, a reranker over a wider pool, and a
dark reranker that costs the order, never the search.

The store is yours (here, an in-memory vector leg and a keyword leg); `HybridRetriever` embeds the
query, fuses the legs, and reranks. Every fallback is named on the result and counted on the watch.
"""

import asyncio
import math
from collections.abc import Sequence
from datetime import date

from llm_ports.ports import Chunk
from llm_ports.rag.fuse import RerankWatch, rrf
from llm_ports.rag.retrieve import HybridRetriever
from llm_ports.testing import StubEmbedder, StubReranker

DOCS = [
    Chunk(id="ship:0", text="Orders ship from the nearest warehouse.", title="Shipping"),
    Chunk(id="bill:0", text="A refund posts within five business days.", title="Billing"),
    Chunk(id="ret:0", text="Return any item within thirty days for a refund.", title="Returns"),
]
EMBEDDER = StubEmbedder(dims=16, stamp="stub@16")
INDEX = {c.id: EMBEDDER.vector(c.text) for c in DOCS}


async def store(
    q: str, vector: Sequence[float] | None, *, pool: int, date_from: date | None, date_to: date | None
) -> list[list[Chunk]]:
    """Two legs: cosine over the index (needs the vector) and a word-overlap keyword leg."""
    by_cos: list[Chunk] = []
    if vector is not None:
        by_cos = sorted(DOCS, key=lambda c: -math.fsum(a * b for a, b in zip(vector, INDEX[c.id], strict=True)))
    words = set(q.lower().split())
    by_kw = sorted(
        (c for c in DOCS if words & set(c.text.lower().strip(".").split())),
        key=lambda c: -len(words & set(c.text.lower().split())),
    )
    return [by_cos[:pool], by_kw[:pool]]


async def main() -> None:
    print("rrf:", [i for i, _ in rrf([["a", "b", "c"], ["c", "a"]])])
    assert [i for i, _ in rrf([["a", "b", "c"], ["c", "a"]])] == ["a", "c", "b"]

    watch = RerankWatch(on_event=lambda level, event, fields: print("event:", event, dict(fields)))
    retriever = HybridRetriever(EMBEDDER, store, StubReranker(), pool=3, watch=watch)
    got = await retriever.retrieve("how long does a refund take", k=2)
    print("reranked:", [c.id for c in got.chunks], "pool", got.pool)
    assert got.rerank is not None and got.rerank.reranked and got.embedded == "ok"
    assert {c.id for c in got.chunks} <= {"bill:0", "ret:0"}

    dark = HybridRetriever(EMBEDDER, store, StubReranker(fail="unavailable"), pool=3, watch=watch)
    for _ in range(3):  # one event for the whole streak
        got = await dark.retrieve("how long does a refund take", k=2)
    assert got.rerank is not None and got.rerank.fallback == "failed" and len(got.chunks) == 2
    print("fallback:", got.rerank.reason, "counts", dict(watch.counts))
    assert watch.counts == {"reranked": 1, "failed": 3, "degenerate": 0}


asyncio.run(main())
