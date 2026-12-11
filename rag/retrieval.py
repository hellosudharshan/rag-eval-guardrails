"""Vector, BM25 and hybrid (reciprocal rank fusion) retrieval with an optional re-ranker."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from rag.chunking import Chunk
from rag.config import get_config
from rag.index import bm25_tokenize, index_dir, load_chunks


@dataclass
class Hit:
    chunk: Chunk
    score: float  # the score used for the final order
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "url": self.chunk.url,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "vector_score": None if self.vector_score is None else round(self.vector_score, 4),
            "bm25_score": None if self.bm25_score is None else round(self.bm25_score, 4),
            "rrf_score": None if self.rrf_score is None else round(self.rrf_score, 5),
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 4),
        }


@dataclass
class SearchResult:
    hits: list[Hit]
    max_similarity: float  # best cosine similarity between question and any chunk
    timings_ms: dict = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Combine ranked lists of ids: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))


class Retriever:
    def __init__(self, chunk_size: int | None = None, mode: str | None = None, rerank: bool | None = None):
        import faiss
        from rank_bm25 import BM25Okapi

        cfg = get_config()
        r = cfg["retrieval"]
        self.chunk_size = chunk_size or cfg["chunking"]["size"]
        self.mode = mode or r["mode"]
        self.rerank = r["rerank"] if rerank is None else rerank
        self.top_k = r["top_k"]
        self.candidates = r["candidates"]
        self.rrf_k = r["rrf_k"]
        self.query_prefix = cfg["embedding"]["query_prefix"]
        if self.mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError(f"unknown retrieval mode {self.mode}")

        self.chunks = load_chunks(self.chunk_size)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.index = faiss.read_index(str(index_dir(self.chunk_size) / "vectors.faiss"))
        self.bm25 = BM25Okapi([bm25_tokenize(c.text) for c in self.chunks])

    # --- individual searches -------------------------------------------------
    def _vector(self, question: str, n: int) -> list[tuple[str, float]]:
        from rag.models import embedder

        q = embedder().encode([self.query_prefix + question], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype=np.float32), n)
        return [(self.chunks[i].chunk_id, float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]

    def _bm25(self, question: str, n: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(bm25_tokenize(question))
        top = np.argsort(scores)[::-1][:n]
        return [(self.chunks[i].chunk_id, float(scores[i])) for i in top if scores[i] > 0]

    # --- main entry point -----------------------------------------------------
    def search(self, question: str, top_k: int | None = None) -> SearchResult:
        top_k = top_k or self.top_k
        n = self.candidates if (self.rerank or self.mode == "hybrid") else top_k
        timings = {}

        t0 = time.perf_counter()
        # The vector search always runs: its best similarity feeds the off-topic guardrail.
        vec = self._vector(question, max(n, 1))
        vec_scores = dict(vec)
        bm = self._bm25(question, n) if self.mode in {"bm25", "hybrid"} else []
        bm_scores = dict(bm)

        if self.mode == "vector":
            ordered = [(cid, s) for cid, s in vec]
            hits = [Hit(self.by_id[cid], s, vector_score=s) for cid, s in ordered[:n]]
        elif self.mode == "bm25":
            hits = [Hit(self.by_id[cid], s, bm25_score=s) for cid, s in bm[:n]]
        else:
            fused = reciprocal_rank_fusion([[c for c, _ in vec], [c for c, _ in bm]], k=self.rrf_k)
            hits = [
                Hit(self.by_id[cid], s, vec_scores.get(cid), bm_scores.get(cid), rrf_score=s)
                for cid, s in list(fused.items())[:n]
            ]
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if self.rerank and hits:
            from rag.models import reranker

            t1 = time.perf_counter()
            scores = reranker().predict([(question, h.chunk.text) for h in hits], show_progress_bar=False)
            for h, s in zip(hits, scores, strict=True):
                h.rerank_score = float(s)
                h.score = float(s)
            hits.sort(key=lambda h: h.score, reverse=True)
            timings["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 1)

        max_sim = vec[0][1] if vec else 0.0
        return SearchResult(hits=hits[:top_k], max_similarity=max_sim, timings_ms=timings)
