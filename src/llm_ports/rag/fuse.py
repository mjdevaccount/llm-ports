"""Fuse ranked lists, then let a cross-encoder reorder the pool without ever losing it.

Example:
    rrf([["a", "b", "c"], ["c", "a"]])  # [("a", ...), ("c", ...), ("b", ...)]
    pool = fuse([vector_leg, keyword_leg], limit=40)  # Chunks, best first, wider than k
    got = await rerank(query, pool, 8, reranker=reranker, text=lambda c: c.text, watch=watch)
    got.items  # the top 8: the reranker's order, or the pool's when it failed or was degenerate

`rrf` and `fuse` are pure. `reorder` is the pure decision over one `Reranked` reply; `rerank` is
`reorder` around one call to the `Reranker` port. A rerank can degrade the ranking, never the
search: any failure (a non-ok outcome, a raising reranker, a reply of the wrong length) and a
degenerate reply (every candidate scored the same, the signature of a broken model rather than of
equal relevance) fall back to the incoming order, cut to k, and name the fallback on the result.
`RerankWatch` counts every fallback by reason and reports a failure streak once.

Invariants:
    - A rerank score is order-only and model-relative (one model emits raw logits, another 0..1).
      The degeneracy guard reads the SPREAD of one reply, never a magnitude, so it holds for both.
    - `rerank` never raises for a reranker failure and never drops a candidate it was not asked to
      cut: the result is always the first k of some order over the input.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from llm_ports.observability import EventHook, guarded_events
from llm_ports.ports import Chunk, Reranked, Reranker

#: The standard reciprocal-rank constant: rank r in a leg contributes 1 / (RRF_K + r).
RRF_K = 60
#: A reply whose scores span less than this is degenerate: the model did not separate anything.
DEGENERATE_SPREAD = 1e-6

#: Why a rerank kept the incoming order: `failed` (the reranker did not score every candidate:
#: a non-ok outcome, an exception, a reply of the wrong length) or `degenerate` (it scored every
#: candidate the same).
Fallback = Literal["failed", "degenerate"]
#: The keys `RerankWatch.counts` holds: every rerank lands in exactly one.
WATCH_KEYS: tuple[str, ...] = ("reranked", "failed", "degenerate")


def rrf(rankings: Sequence[Sequence[str]], *, k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked id lists by reciprocal rank: each id scores the sum over legs of 1 / (k + rank).

    Pure. Ranks are 1-based. An id repeated inside one leg counts once, at its first rank. Ties
    keep the order in which ids were first seen, reading the legs in the order given, so the
    result is deterministic.

    Args:
        rankings: One list of ids per leg, best first. An empty leg contributes nothing.
        k: The rank constant; larger flattens the gap between the top ranks.

    Returns:
        `(id, fused score)` pairs, best first. No legs or only empty legs give `[]`.

    Raises:
        ValueError: `k` is negative (a rank of 1 would then divide by a non-positive number).
    """
    if k < 0:
        raise ValueError(f"rrf k must be >= 0, got {k}")
    score: dict[str, float] = {}
    for leg in rankings:
        seen: set[str] = set()
        rank = 0
        for item in leg:
            if item in seen:
                continue
            seen.add(item)
            rank += 1
            score[item] = score.get(item, 0.0) + 1.0 / (k + rank)
    first = {item: i for i, item in enumerate(score)}  # dict order is first-seen order
    return sorted(score.items(), key=lambda p: (-p[1], first[p[0]]))


def fuse(legs: Sequence[Sequence[Chunk]], *, k: int = RRF_K, limit: int | None = None) -> list[Chunk]:
    """Fuse ranked chunk lists by `rrf` over their ids.

    Pure. A chunk found by several legs appears once, as the first leg that found it returned it,
    with `score` replaced by the fused score (order-only, like every `Chunk.score`).

    Args:
        legs: One ranked list per leg (a vector leg, a keyword leg, ...), best first.
        k: The rank constant (`rrf`).
        limit: The most chunks to return; None returns every fused chunk.

    Returns:
        The fused chunks, best first.

    Raises:
        ValueError: `k` is negative, or `limit` is negative.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"fuse limit must be >= 0, got {limit}")
    found: dict[str, Chunk] = {}
    for leg in legs:
        for chunk in leg:
            found.setdefault(chunk.id, chunk)
    fused = rrf([[c.id for c in leg] for leg in legs], k=k)
    if limit is not None:
        fused = fused[:limit]
    return [replace(found[cid], score=s) for cid, s in fused]


@dataclass(frozen=True)
class Reranking[T]:
    """What a rerank kept: the top items, in the order that stood, and why that order stood.

    Attributes:
        items: At most k of the input items, best first.
        scores: The reranker's score for each of `items`, aligned; `()` when the rerank fell back.
        fallback: None when the reranker's order stood; else why the incoming order did.
        reason: One line naming the fallback; None when the reranker's order stood.
        candidates: How many items the reranker was asked to order.

    Invariants:
        - `fallback is None` exactly when `len(scores) == len(items)` and the reranker's order stood.
    """

    items: tuple[T, ...]
    scores: tuple[float, ...] = ()
    fallback: Fallback | None = None
    reason: str | None = None
    candidates: int = 0

    @property
    def reranked(self) -> bool:
        """True when the reranker's order stood."""
        return self.fallback is None


def _spread(scores: Sequence[float]) -> float:
    return max(scores) - min(scores)


def reorder[T](items: Sequence[T], reply: Reranked, k: int, *, min_spread: float = DEGENERATE_SPREAD) -> Reranking[T]:
    """Decide the top `k` of `items` from one reranker reply.

    Pure. An `ok` reply with one score per item reorders by score, best first; equal scores keep
    the incoming order. Anything else keeps the incoming order: a non-ok reply or one whose score
    count is not the item count is `failed`; two or more scores spanning less than `min_spread`
    are `degenerate`.

    Args:
        items: The candidates, in the order to keep on a fallback (a fused pool, best first).
        reply: The reranker's reply for exactly these items, in this order.
        k: The most items to keep.
        min_spread: The smallest score spread that counts as a real ordering.

    Returns:
        The kept items and why their order stood. Never raises.
    """
    n = len(items)
    top = tuple(items[: max(k, 0)])
    if not reply.ok:
        why = f"rerank {reply.outcome}: {reply.reason or ''}".rstrip(": ")
        return Reranking(top, fallback="failed", reason=why, candidates=n)
    if len(reply.scores) != n:
        why = f"rerank scored {len(reply.scores)} of {n} candidates"
        return Reranking(top, fallback="failed", reason=why, candidates=n)
    if n > 1 and _spread(reply.scores) < min_spread:
        why = f"rerank scored all {n} candidates within {_spread(reply.scores):.3g}: a broken model, not a ranking"
        return Reranking(top, fallback="degenerate", reason=why, candidates=n)
    ranked = sorted(range(n), key=lambda i: (-reply.scores[i], i))[: max(k, 0)]
    return Reranking(tuple(items[i] for i in ranked), tuple(reply.scores[i] for i in ranked), candidates=n)


class RerankWatch:
    """Counts reranks by how they ended and reports the ones that fell back.

    One watch per retrieval surface, shared across calls (a module-level watch survives a
    retriever built per request). A failure streak is reported once at WARNING, as
    `rag_rerank_fallback`, and its end at INFO, as `rag_rerank_recovered`: a dark reranker does not
    write a line per search. A degenerate reply is reported at ERROR, as `rag_rerank_degenerate`,
    every time: a model that answers but cannot rank must be fixed, not absorbed.

    Args:
        on_event: Where the events go; None writes to the stdlib logger `llm_ports.rag`.

    Attributes:
        counts: Reranks by ending, one of `WATCH_KEYS`; a consumer exports these as counters.
    """

    def __init__(self, on_event: EventHook | None = None) -> None:
        self._emit = guarded_events(on_event, "llm_ports.rag")
        self.counts: Counter[str] = Counter({key: 0 for key in WATCH_KEYS})
        self._down = False

    @property
    def down(self) -> bool:
        """True inside a failure streak (the last rerank failed and the streak was reported)."""
        return self._down

    def saw(self, got: Reranking[object]) -> None:
        """Count one rerank and report it when it fell back. Never raises past the event hook."""
        key = got.fallback or "reranked"
        self.counts[key] += 1
        fields = {"reason": got.reason, "candidates": got.candidates}
        if got.fallback == "degenerate":
            self._emit(logging.ERROR, "rag_rerank_degenerate", fields)
        elif got.fallback == "failed" and not self._down:
            self._down = True
            self._emit(logging.WARNING, "rag_rerank_fallback", fields)
        elif got.fallback is None and self._down:
            self._down = False
            self._emit(logging.INFO, "rag_rerank_recovered", {"failed": self.counts["failed"]})


async def rerank[T](
    query: str,
    items: Sequence[T],
    k: int,
    *,
    reranker: Reranker,
    text: Callable[[T], str],
    min_spread: float = DEGENERATE_SPREAD,
    watch: RerankWatch | None = None,
) -> Reranking[T]:
    """Rerank `items` against `query` and keep the top `k`, falling back to their incoming order.

    One call to `reranker` (none for no items). A reranker that raises despite its port is a
    `failed` fallback with the exception named in `reason`; cancellation still propagates.

    Args:
        query: The search query.
        items: The candidates, best first by the order to keep on a fallback (a fused pool wider
            than k, so the reranker can lift a mid-pool candidate).
        k: The most items to keep.
        reranker: The cross-encoder.
        text: What the reranker reads for one item (a header with its title and date grounds a
            short chunk).
        min_spread: The degeneracy guard (`reorder`).
        watch: Counts and reports the ending; None counts nothing.

    Returns:
        The kept items and why their order stood. Never raises for a reranker failure.
    """
    if not items:
        return Reranking(())
    try:
        reply = await reranker.rerank(query, [text(i) for i in items])
    except Exception as exc:  # the port says never raise; a reranker that does still costs only the order
        got: Reranking[T] = Reranking(
            tuple(items[: max(k, 0)]),
            fallback="failed",
            reason=f"rerank raised {type(exc).__name__}: {exc}"[:200],
            candidates=len(items),
        )
    else:
        got = reorder(items, reply, k, min_spread=min_spread)
    if watch is not None:
        watch.saw(got)
    return got


__all__ = [
    "DEGENERATE_SPREAD",
    "RRF_K",
    "WATCH_KEYS",
    "Fallback",
    "RerankWatch",
    "Reranking",
    "fuse",
    "reorder",
    "rerank",
    "rrf",
]
