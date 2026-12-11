"""Turn downloaded PDF and HTML files into clean text pages.

Output: data/parsed/<doc_id>.json with the title, source URL and a list of pages:
    {"doc_id": ..., "title": ..., "url": ..., "pages": [{"page": 1, "text": ...}, ...]}
HTML pages count as a single page.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag.config import get_config, path

# Note: ASP.NET pages (like rbi.org.in) wrap the whole page in a <form>, so we never drop <form>.
# Content containers we know about, tried in order (RBI FAQ pages use #example-min).
HTML_CONTENT_SELECTORS = ["#example-min", "main", "article", "#content", ".content_area"]


def clean_text(text: str) -> str:
    text = text.replace(" ", " ").replace("​", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_html(raw: bytes) -> tuple[str, str]:
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "iframe"]):
        tag.decompose()
    container = None
    for selector in HTML_CONTENT_SELECTORS:
        container = soup.select_one(selector)
        if container and len(container.get_text(strip=True)) > 200:
            break
        container = None
    container = container or soup.body or soup

    text = container.get_text("\n", strip=True)
    title = _html_title(container, soup, text)
    return clean_text(title), clean_text(text)


_NOT_A_TITLE = re.compile(r"^(\d+\s*kb|date\s*:.*|date|[A-Z][a-z]{2} \d{1,2}, \d{4})$", re.I)


def _html_title(container, soup, text: str) -> str:
    """First real heading. RBI pages put a file size ("136 kb") and a date before the title."""
    for el in container.select(".tableheader, h1, h2"):
        candidate = el.get_text(" ", strip=True)
        if len(candidate) > 3 and not _NOT_A_TITLE.match(candidate):
            return candidate
    for line in text.splitlines()[:6]:
        if len(line) > 3 and not _NOT_A_TITLE.match(line.strip()):
            return line.strip()
    return soup.title.get_text(strip=True) if soup.title else ""


def parse_pdf(file: Path) -> tuple[str, list[str]]:
    reader = PdfReader(str(file))
    pages = []
    for page in reader.pages:
        try:
            pages.append(clean_text(page.extract_text() or ""))
        except Exception:  # a broken page shouldn't drop the whole document
            pages.append("")
    title = ""
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title).strip()
    return title, pages


def parse_all() -> dict:
    cfg = get_config()
    raw_dir = path(cfg["data"]["raw_dir"])
    out_dir = path(cfg["data"]["parsed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((raw_dir / "manifest.json").read_text())

    stats = {"documents": 0, "pages": 0, "chars": 0, "empty": []}
    for doc_id, meta in manifest.items():
        file = raw_dir / meta["file"]
        if file.suffix == ".pdf":
            found_title, page_texts = parse_pdf(file)
        else:
            found_title, text = parse_html(file.read_bytes())
            page_texts = [text]
        pages = [{"page": i + 1, "text": t} for i, t in enumerate(page_texts) if len(t) > 40]
        if not pages:  # e.g. a scanned PDF with no text layer
            stats["empty"].append(doc_id)
            continue
        title = meta.get("title") or found_title or doc_id
        doc = {"doc_id": doc_id, "title": title, "url": meta["url"], "pages": pages}
        (out_dir / f"{doc_id}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        stats["documents"] += 1
        stats["pages"] += len(pages)
        stats["chars"] += sum(len(p["text"]) for p in pages)

    print(
        f"parsed {stats['documents']} documents, {stats['pages']} pages, "
        f"{stats['chars'] / 1e6:.2f}M characters; no text in: {stats['empty'] or 'none'}"
    )
    return stats


def load_parsed() -> list[dict]:
    cfg = get_config()
    out_dir = path(cfg["data"]["parsed_dir"])
    return [json.loads(f.read_text()) for f in sorted(out_dir.glob("*.json"))]


if __name__ == "__main__":
    parse_all()
