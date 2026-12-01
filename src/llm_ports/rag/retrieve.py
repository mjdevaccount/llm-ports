"""A reference `Retriever`: embed the query, fuse the store's legs into a pool, rerank to k.

Example:
    retriever = HybridRetriever(embedder, store, reranker, pool=40)
    got = await retriever.retrieve("how long does a refund take", k=8)
    got.chunks, got.embedded, got.rerank  # the answer and how each stage ended
    await retriever.search("how long does a refund take", k=8)  # the `Retriever` port: chunks only

The store is the consumer's: a callable that runs its legs (a vector leg, a keyword leg, a SQL
query that fuses in the database) and returns one ranked list per leg. The retriever owns the
composition: the query embedding, `rag.fuse.fuse` over the legs, a pool wider than k so the
reranker can lift a mid-pool chunk, and the rerank with its fallback (`rag.fuse.rerank`).

Each model stage degrades the ranking, never the search. An embedding that fails sends the store
no vector, so the legs that need none still answer; a rerank that fails or is degenerate keeps
the fused order. Both are named on the `Retrieval`, counted on the retriever and reported through
its event hook.

Invariants:
    - A blank query returns no chunks and calls nothing.
    - At most `k` chunks come back, best first, each with an order-only `score`.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

from llm_ports.observability import EventHook, guarded_events
from llm_ports.ports import Chunk, Embedder, Outcome, Reranker
from llm_ports.rag.fuse import DEGENERATE_SPREAD, RRF_K, Reranking, RerankWatch, fuse, rerank


class Store(Protocol):
    """The consumer's search legs: a query and its vector to one ranked chunk list per leg."""

    async def __call__(
        self,
        q: str,
        vector: Sequence[float] | None,
        *,
        pool: int,
        date_from: date | None,
        date_to: date | None,
    ) -> Sequence[Sequence[Chunk]]:
        """Return up to `pool` chunks per leg, best first.

        Args:
            q: The query text (a keyword leg reads it).
            vector: The query embedding; None when the embedding failed or no embedder is set,
                so a leg that needs a vector returns nothing and the others still answer.
            pool: The most chunks each leg should return.
            date_from: Lower bound on `Chunk.as_of`; None leaves it open.
            date_to: Upper bound on `Chunk.as_of`; None leaves it open.

        Raises:
            Exception: Whatever the store raises; a store failure is not "nothing found", so it propagates.
        """
        ...


@dataclass(frozen=True)
class Retrieval:
    """One retrieval and how each stage ended.

    Attributes:
        query: The query as searched (stripped).
        chunks: At most k chunks, best first.
        pool: How many fused candidates the store's legs gave before the cut to k.
        embedded: The embedding's outcome; None when no embedder is set or nothing was searched.
        embed_reason: One line naming an embedding failure; None otherwise.
        rerank: How the rerank ended; None when no reranker is set or the pool was empty.
    """

    query: str
    chunks: tuple[Chunk, ...]
    pool: int = 0
    embedded: Outcome | None = None
    embed_reason: str | None = None
    rerank: Reranking[Chunk] | None = None


def chunk_text(chunk: Chunk) -> str:
    """Return what the reranker reads by default: the chunk's title and date, then its text.

    A short chunk with no header is often unanswerable on its own; the header grounds it, the
    way a chunk header grounds its embedding.
    """
    head = " ".join(p for p in (chunk.title, f"({chunk.as_of.isoformat()})" if chunk.as_of else "") if p)
    return f"{head}: {chunk.text}" if head else chunk.text


class HybridRetriever:
    """A `Retriever` over an `Embedder`, the consumer's `Store` and an optional `Reranker`.

    Args:
        embedder: Embeds the query (`input_type="query"`); None searches with no vector.
        store: The search legs.
        reranker: Reorders the fused pool to k; None keeps the fused order.
        pool: The chunks each leg returns, and the fused candidates the reranker reads (at least k).
            A leg cut at k would fuse on too little: a chunk second in both legs can beat one first
            in only one.
        rrf_k: The reciprocal-rank constant (`rag.fuse.rrf`).
        text: What the reranker reads per chunk.
        min_spread: The rerank degeneracy guard (`rag.fuse.reorder`).
        watch: Counts and reports rerank endings; None makes one. Pass a shared watch when the
            retriever is built per request.
        on_event: Where an embedding failure is reported; None writes to the logger `llm_ports.rag`.

    Attributes:
        watch: The rerank watch (its `counts`).
        embed_counts: Embeddings by outcome.
    """

    def __init__(
        self,
        embedder: Embedder | None,
        store: Store,
        reranker: Reranker | None = None,
        *,
        pool: int = 40,
        rrf_k: int = RRF_K,
        text: Callable[[Chunk], str] = chunk_text,
        min_spread: float = DEGENERATE_SPREAD,
        watch: RerankWatch | None = None,
        on_event: EventHook | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._pool = pool
        self._rrf_k = rrf_k
        self._text = text
        self._min_spread = min_spread
        self._emit = guarded_events(on_event, "llm_ports.rag")
        self.watch: RerankWatch = watch or RerankWatch(on_event)
        self.embed_counts: Counter[str] = Counter()

    async def _embed(self, q: str) -> tuple[tuple[float, ...] | None, Outcome | None, str | None]:
        if self._embedder is None:
            return None, None, None
        try:
            got = await self._embedder.embed([q], input_type="query")
        except Exception as exc:  # the port says never raise; one that does costs only the vector leg
            outcome: Outcome = "request_fault"
            reason: str | None = f"embed raised {type(exc).__name__}: {exc}"[:200]
            vector = None
        else:
            outcome, reason = got.outcome, got.reason
            vector = got.vectors[0] if got.ok and len(got.vectors) == 1 else None
            if got.ok and vector is None:
                outcome, reason = "invalid", f"embed returned {len(got.vectors)} vectors for 1 query"
        self.embed_counts[outcome] += 1
        if vector is None:
            self._emit(logging.WARNING, "rag_embed_fallback", {"outcome": outcome, "reason": reason})
        return vector, outcome, reason

    async def retrieve(
        self, q: str, *, k: int = 8, date_from: date | None = None, date_to: date | None = None
    ) -> Retrieval:
        """Search for `q` and report how each stage ended.

        Args:
            q: The query; blank returns an empty `Retrieval` and calls nothing.
            k: The most chunks to return.
            date_from: Lower bound on `Chunk.as_of`, passed to the store.
            date_to: Upper bound on `Chunk.as_of`, passed to the store.

        Returns:
            The chunks and the stage endings. Never raises for a model failure.

        Raises:
            Exception: Whatever the store raises.
        """
        q = q.strip()
        if not q or k <= 0:
            return Retrieval(q, ())
        vector, embedded, embed_reason = await self._embed(q)
        width = max(self._pool, k)
        legs = await self._store(q, vector, pool=width, date_from=date_from, date_to=date_to)
        pool = fuse(legs, k=self._rrf_k, limit=width)
        if self._reranker is None or not pool:
            return Retrieval(q, tuple(pool[:k]), len(pool), embedded, embed_reason)
        got = await rerank(
            q, pool, k, reranker=self._reranker, text=self._text, min_spread=self._min_spread, watch=self.watch
        )
        chunks = got.items
        if got.reranked:  # the chunk carries the score of the order that stood
            chunks = tuple(replace(c, score=s) for c, s in zip(got.items, got.scores, strict=True))
        return Retrieval(q, chunks, len(pool), embedded, embed_reason, got)

    async def search(
        self, q: str, *, k: int = 8, date_from: date | None = None, date_to: date | None = None
    ) -> list[Chunk]:
        """Return up to `k` chunks for `q`, best first (the `Retriever` port).

        An empty or blank `q` returns `[]`. Finding nothing is an empty list; a model failure
        degrades the order (`retrieve` names it). Raises whatever the store raises.
        """
        return list((await self.retrieve(q, k=k, date_from=date_from, date_to=date_to)).chunks)


__all__ = ["HybridRetriever", "Retrieval", "Store", "chunk_text"]
