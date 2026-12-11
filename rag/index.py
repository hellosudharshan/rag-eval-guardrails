"""Build the search indexes for one chunk size (or all sizes used by the experiments).

For chunk size N we write data/index/cs<N>/:
    chunks.jsonl     one chunk per line (text + doc id, title, url, page)
    vectors.faiss    normalized bge-small embeddings in a FAISS inner-product index
The BM25 index is rebuilt from chunks.jsonl when it is loaded (takes about a second).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from rag.chunking import Chunk, chunk_documents
from rag.config import get_config, path

_STOPWORDS = set(
    "a an and are as at be by for from has have how i in is it its of on or that the this to was "
    "what when where which who will with can do does my me under".split()
)


def bm25_tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def index_dir(chunk_size: int) -> Path:
    return path(get_config()["data"]["index_dir"]) / f"cs{chunk_size}"


def build_index(chunk_size: int, overlap: int | None = None) -> dict:
    import faiss

    from rag.models import count_tokens, embedder
    from rag.parse import load_parsed

    cfg = get_config()
    overlap = cfg["chunking"]["overlap"] if overlap is None else overlap
    overlap = min(overlap, chunk_size // 4)  # keep overlap proportionate for small chunks

    t0 = time.perf_counter()
    docs = load_parsed()
    chunks = chunk_documents(docs, chunk_size, overlap, count_tokens)
    t_chunk = time.perf_counter() - t0

    texts = [c.text for c in chunks]
    vectors = (
        embedder()
        .encode(
            texts,
            batch_size=cfg["embedding"]["batch_size"],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        .astype(np.float32)
    )
    t_embed = time.perf_counter() - t0 - t_chunk

    out = index_dir(chunk_size)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(out / "vectors.faiss"))

    max_len = embedder().max_seq_length
    truncated = sum(1 for c in chunks if c.n_tokens > max_len - 2)
    stats = {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "documents": len(docs),
        "chunks": len(chunks),
        "avg_tokens": round(float(np.mean([c.n_tokens for c in chunks])), 1),
        "chunks_truncated_by_embedder": truncated,
        "chunk_seconds": round(t_chunk, 1),
        "embed_seconds": round(t_embed, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
    return stats


def load_chunks(chunk_size: int) -> list[Chunk]:
    with (index_dir(chunk_size) / "chunks.jsonl").open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--all-sizes", action="store_true", help="build every size in eval.chunk_sizes")
    args = parser.parse_args()
    cfg = get_config()
    sizes = cfg["eval"]["chunk_sizes"] if args.all_sizes else [args.chunk_size or cfg["chunking"]["size"]]
    for size in sizes:
        build_index(size)
