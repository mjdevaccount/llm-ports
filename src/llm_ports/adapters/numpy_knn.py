"""Exact cosine nearest neighbours over an in-memory matrix, on numpy (extra `[knn]`).

The ranking side of the parity gate (`rag.metrics.parity_scores`): every query is a row of the
corpus matrix itself, and its neighbours are the k nearest OTHER rows by exact cosine, so the gate
measures the embedding space and not an approximate index's recall.

`sklearn.neighbors.NearestNeighbors(metric="cosine", algorithm="brute")` answers the same question
and was not used: it normalises a copy of the corpus (a second full matrix in memory, which a large
corpus cannot afford), and its tie order is not stated, so two runs over a corpus with duplicate
rows need not agree.

Invariants:
    - Exact: no index, no sampling. Ties break on row order, so a run is reproducible.
    - A query never returns itself.
    - `x` is normalised IN PLACE (row-wise, float division): the caller's matrix is changed, and
      no second copy of the corpus is allocated.
    - Raises `ValueError` on a query row out of range or a `k` below 1; never on a zero row (its
      similarities are NaN and it ranks last).

Rationale: ADR-0050.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llm_ports._extras import extra

with extra("knn"):
    import numpy as np

#: Below every cosine (>= -1) and above the query's own -inf: a zero row ranks last, never as the query.
_NO_SIMILARITY = -2.0


def exact_neighbours(ids: Sequence[str], x: Any, queries: Sequence[int], k: int) -> list[list[str]]:
    """Return the group ids of the `k` nearest other rows for each query row.

    Args:
        ids: The group id of each row of `x` (several rows may share one).
        x: A 2-D float numpy array, one row per item; normalised in place.
        queries: Row indexes of `x` to query.
        k: Neighbours per query; capped at `len(ids) - 1`.

    Returns:
        One list per query, nearest first, of `ids` entries.

    Raises:
        ValueError: `k` is below 1, `x` has no other row, or `ids` and `x` disagree in length.
        IndexError: A query row is out of range.
    """
    if k < 1 or len(ids) < 2 or len(ids) != len(x):
        raise ValueError(f"exact_neighbours: k={k}, {len(ids)} ids, {len(x)} rows")
    with np.errstate(invalid="ignore", divide="ignore"):
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    kk = min(k, len(ids) - 1)  # the query itself sits last (-inf), so kk never reaches it
    out: list[list[str]] = []
    for q in queries:
        sims = np.nan_to_num(x @ x[q], nan=_NO_SIMILARITY)
        sims[q] = -np.inf
        top = np.argpartition(-sims, kk - 1)[:kk]
        out.append([ids[i] for i in top[np.lexsort((top, -sims[top]))]])
    return out


__all__ = ["exact_neighbours"]
