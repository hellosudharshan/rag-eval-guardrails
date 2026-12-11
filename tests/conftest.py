"""Shared fakes: a tiny in-memory retriever so tests need no models, index or network."""

from __future__ import annotations

import pytest

from rag.chunking import Chunk
from rag.retrieval import Hit, SearchResult

DOCS = [
    (
        "rbi-neft#0",
        "rbi-neft",
        "NEFT FAQs",
        "NEFT is a nation-wide payment system. It operates 24x7 on all days.",
    ),
    (
        "rbi-sgb#0",
        "rbi-sgb",
        "Sovereign Gold Bond FAQs",
        "SGBs are government securities denominated in grams of gold.",
    ),
]


class FakeRetriever:
    mode, chunk_size, rerank = "hybrid", 512, False

    def __init__(self, similarity: float = 0.8):
        self.similarity = similarity

    def search(self, question: str, top_k: int | None = None) -> SearchResult:
        chunks = [
            Chunk(cid, did, title, f"https://example.org/{did}", 1, text, len(text.split()))
            for cid, did, title, text in DOCS
        ]
        hits = [Hit(c, 1.0 - i * 0.1, vector_score=0.8) for i, c in enumerate(chunks)]
        return SearchResult(hits=hits, max_similarity=self.similarity, timings_ms={"retrieval_ms": 1.0})


@pytest.fixture(autouse=True)
def _tmp_traces(tmp_path, monkeypatch):
    from rag.config import get_config

    monkeypatch.setitem(get_config()["tracing"], "path", str(tmp_path / "traces.jsonl"))
    yield
