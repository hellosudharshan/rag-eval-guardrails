import pytest

from rag.chunking import chunk_documents, chunk_text, split_sentences, word_count


def test_split_sentences():
    assert split_sentences("One. Two? Three!\nFour") == ["One.", "Two?", "Three!", "Four"]


def test_chunks_respect_size():
    text = " ".join(f"Sentence number {i} has five words." for i in range(100))  # 6 words each
    chunks = chunk_text(text, size=30, overlap=0)
    assert all(word_count(c) <= 30 for c in chunks)
    assert " ".join(chunks).count("Sentence number") == 100  # nothing lost, nothing duplicated


def test_overlap_repeats_tail_sentences():
    text = " ".join(f"S{i} a b c d." for i in range(20))  # 5 words per sentence
    chunks = chunk_text(text, size=20, overlap=5)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.split(".")[0] in prev  # first sentence of next chunk ends the previous one


def test_long_sentence_is_split():
    text = " ".join(["word"] * 250)
    chunks = chunk_text(text, size=100, overlap=10)
    assert len(chunks) >= 3
    assert all(word_count(c) <= 100 for c in chunks)


def test_invalid_args():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=10, overlap=10)


def test_chunk_documents_keeps_metadata():
    docs = [
        {"doc_id": "d1", "title": "T", "url": "https://x", "pages": [{"page": 3, "text": "A b c. D e f."}]}
    ]
    chunks = chunk_documents(docs, size=4, overlap=0)
    assert [c.chunk_id for c in chunks] == ["d1#0", "d1#1"]
    assert all(c.page == 3 and c.url == "https://x" for c in chunks)
