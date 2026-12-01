# Chunk, embed, rerank, score

Chunking with overlap and a header, skip-unchanged by content hash, a vector space named by its stamp, and the ranking metrics a parity gate reads.

```{.python title="examples/rag_chunk_and_score.py"}
--8<-- "examples/rag_chunk_and_score.py"
```

Source: [`examples/rag_chunk_and_score.py`](https://github.com/mjdevaccount/llm-ports/blob/main/examples/rag_chunk_and_score.py)

## Fuse, rerank, fall back

`rag.fuse` fuses ranked legs by reciprocal rank and reranks a pool wider than k; a reranker that fails, or scores every candidate the same, keeps the fused order and says so. `rag.retrieve.HybridRetriever` composes an `Embedder`, your store and a `Reranker` into the `Retriever` port.

```{.python title="examples/rag_hybrid_retrieve.py"}
--8<-- "examples/rag_hybrid_retrieve.py"
```

Source: [`examples/rag_hybrid_retrieve.py`](https://github.com/mjdevaccount/llm-ports/blob/main/examples/rag_hybrid_retrieve.py)
