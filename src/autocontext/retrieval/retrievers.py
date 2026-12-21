"""BM25, dense and hybrid retrieval over a KnowledgeIndex.

Hybrid retrieval fuses the two rankings with reciprocal rank fusion (RRF): each chunk gets
sum(1 / (rrf_k + rank)) over the rankings it appears in. RRF uses ranks only, so the very
different score scales of BM25 and cosine similarity do not need calibrating.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from autocontext.index.store import KnowledgeIndex
from autocontext.ingest.documents import Chunk

Method = Literal["bm25", "dense", "hybrid"]
METHODS: tuple[Method, ...] = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int
    bm25_rank: int | None = None
    dense_rank: int | None = None
    similarity: float | None = None  # cosine similarity between question and chunk


@dataclass
class RetrievalResult:
    query: str
    method: Method
    hits: list[ScoredChunk]
    top_similarity: float
    latency_ms: float
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def doc_ids(self) -> list[str]:
        """Document ids in rank order, without repeats."""
        return list(dict.fromkeys(h.chunk.doc_id for h in self.hits))


class Retriever:
    def __init__(self, index: KnowledgeIndex, candidate_depth: int = 20, rrf_k: int = 60):
        self.index = index
        self.depth = min(candidate_depth, len(index.chunks))
        self.rrf_k = rrf_k

    def search(self, query: str, method: Method = "hybrid", k: int = 5) -> RetrievalResult:
        if method not in METHODS:
            raise ValueError(f"unknown retrieval method {method!r}")
        if not query.strip():
            raise ValueError("query is empty")
        k = max(1, min(k, len(self.index.chunks)))
        start = time.perf_counter()
        timings: dict[str, float] = {}

        t = time.perf_counter()
        qvec = self.index.embedder.embed([query])[0]
        sims = self.index.vectors @ qvec  # cosine: vectors are normalised
        timings["embed_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        bm25_scores = self.index.bm25.scores(query)
        bm25_order = [int(i) for i in np.argsort(-bm25_scores, kind="stable") if bm25_scores[i] > 0][: self.depth]
        timings["bm25_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        dense_ids, _ = self.index.dense_search(qvec, self.depth)
        dense_order = [int(i) for i in dense_ids]
        timings["faiss_ms"] = (time.perf_counter() - t) * 1000

        bm25_rank = {i: r + 1 for r, i in enumerate(bm25_order)}
        dense_rank = {i: r + 1 for r, i in enumerate(dense_order)}

        if method == "bm25":
            ranked = [(i, float(bm25_scores[i])) for i in bm25_order]
        elif method == "dense":
            ranked = [(i, float(sims[i])) for i in dense_order]
        else:
            fused: dict[int, float] = {}
            for order in (bm25_order, dense_order):
                for r, i in enumerate(order):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
            ranked = sorted(fused.items(), key=lambda x: (-x[1], dense_rank.get(x[0], 10**9)))

        hits = [
            ScoredChunk(self.index.chunks[i], score, rank + 1, bm25_rank.get(i), dense_rank.get(i), float(sims[i]))
            for rank, (i, score) in enumerate(ranked[:k])
        ]
        return RetrievalResult(
            query=query,
            method=method,
            hits=hits,
            top_similarity=float(sims.max()),
            latency_ms=(time.perf_counter() - start) * 1000,
            timings=timings,
        )
