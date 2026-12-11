"""Split page text into overlapping chunks of roughly `size` tokens.

We split on sentence boundaries, pack sentences until the next one would exceed the
size, then start the next chunk with the last few sentences (up to `overlap` tokens).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

TokenCounter = Callable[[str], int]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def word_count(text: str) -> int:
    """Fallback token counter (used in tests): one token per word."""
    return len(text.split())


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    page: int
    text: str
    n_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def _split_long(sentence: str, size: int, count: TokenCounter) -> list[str]:
    """Cut a sentence longer than `size` tokens into word windows of about `size` tokens."""
    words = sentence.split()
    tokens_per_word = max(count(sentence) / max(len(words), 1), 1e-6)
    window = max(1, int(size / tokens_per_word))
    return [" ".join(words[i : i + window]) for i in range(0, len(words), window)]


def chunk_text(text: str, size: int, overlap: int, count: TokenCounter = word_count) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")

    sentences: list[tuple[str, int]] = []
    for s in split_sentences(text):
        n = count(s)
        if n > size:
            sentences.extend((p, count(p)) for p in _split_long(s, size, count))
        else:
            sentences.append((s, n))

    chunks: list[str] = []
    current: list[tuple[str, int]] = []
    current_len = 0
    for sentence, n in sentences:
        if current and current_len + n > size:
            chunks.append(" ".join(s for s, _ in current))
            # carry the tail of this chunk into the next one
            kept, kept_len = [], 0
            for s, m in reversed(current):
                if kept_len + m > overlap:
                    break
                kept.insert(0, (s, m))
                kept_len += m
            current, current_len = kept, kept_len
        current.append((sentence, n))
        current_len += n
    if current:
        chunks.append(" ".join(s for s, _ in current))
    return chunks


def chunk_documents(
    docs: list[dict], size: int, overlap: int, count: TokenCounter = word_count
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        n = 0
        for page in doc["pages"]:
            for text in chunk_text(page["text"], size, overlap, count):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc['doc_id']}#{n}",
                        doc_id=doc["doc_id"],
                        title=doc["title"],
                        url=doc["url"],
                        page=page["page"],
                        text=text,
                        n_tokens=count(text),
                    )
                )
                n += 1
    return chunks
