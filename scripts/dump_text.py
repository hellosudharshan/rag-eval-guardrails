"""Print parsed documents (used once to write the golden set from the real text)."""

import sys

from rag.parse import load_parsed

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
for doc in load_parsed():
    text = "\n".join(p["text"] for p in doc["pages"])
    print(f"\n===== {doc['doc_id']} | {doc['title']} | pages={len(doc['pages'])} chars={len(text)}")
    print(text[:limit])
