---
status: accepted
date: 2026-12-01
---

# Two embedding spaces are compared chunk-as-query, exactly

## Context and problem statement

Moving a corpus from one embedding space to another (a new model, a new dimension, a self-hosted
model replacing a hosted one) needs a gate: does the new space retrieve at least as well as the
old? Once the old model is gone a text query can no longer be embedded in the old space, so the
comparison cannot use text queries at all. What both spaces still hold is the corpus itself.

## Decision drivers

- No text query: the old space may no longer be embeddable.
- A known relevant set without labels.
- The gate measures the SPACE, not an approximate index's recall.
- Reproducible: two runs over the same vectors give the same numbers.
- A large corpus fits once in memory, not twice.

## Considered options

1. Leave the scoring and the ranking in each consumer.
2. Pure `rag.metrics.parity_scores` over `(query group, old ranking, new ranking)` rows, judged by
   the existing `clears`; the exact ranking in a numpy adapter, `adapters.numpy_knn`.
3. Rank with `sklearn.neighbors.NearestNeighbors(metric="cosine", algorithm="brute")`.

## Decision outcome

Option 2. CHUNK-AS-QUERY: each query is a chunk of the corpus, its relevant set is its own
document (the sibling chunks, identical text in both spaces, so the chunker is held fixed), and
each space ranks the k nearest OTHER chunks. `parity_scores` reports `old_hit{k}`, `new_hit{k}` and
`agree{k}` (Jaccard of the two top-k sets), rounded to the precision `clears` compares at.
`exact_neighbours` ranks by exact cosine, breaks ties on row order, never returns the query, and
normalises the caller's matrix in place.

Option 3 was rejected: it normalises a copy of the corpus (a second full matrix) and does not
state its tie order, so a corpus with duplicate chunks need not rank the same way twice.

The core keeps no numpy import (the layering contract); the ranking is an adapter with its own
extra, `[knn]`, outside `all`.

### Consequences

- Good: the gate's numbers mean the same thing for every consumer, and a stored run can be
  re-scored from its rows.
- Neutral: `exact_neighbours` changes the caller's matrix; a caller that still needs the raw
  vectors passes a copy.
- Neutral: a zero row (no direction) ranks below every real row and is never the query itself.
