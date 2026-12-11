"""Lazy loaders for the local models, so importing the package stays cheap (tests, CI)."""

from __future__ import annotations

from functools import lru_cache

from rag.config import get_config


@lru_cache
def embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(get_config()["embedding"]["model"], device="cpu")


@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(get_config()["retrieval"]["reranker_model"], device="cpu")


@lru_cache
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(get_config()["embedding"]["model"])


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False))
