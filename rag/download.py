"""Download the public documents listed in config/sources.yaml into data/raw/.

Each document keeps its source URL in data/raw/manifest.json so answers can cite it.
Already-downloaded files are skipped. Failures are reported, not fatal.
"""

from __future__ import annotations

import json
import sys
import time

import requests
import yaml

from rag.config import get_config, path

HEADERS = {"User-Agent": "Mozilla/5.0 (rag-eval-guardrails; research use of public documents)"}


def load_sources() -> list[dict]:
    cfg = get_config()
    return yaml.safe_load(path(cfg["data"]["sources"]).read_text(encoding="utf-8"))["documents"]


def _kind(url: str, content_type: str, body: bytes) -> str:
    if body[:5] == b"%PDF-" or url.lower().endswith(".pdf") or "pdf" in content_type:
        return "pdf"
    return "html"


def download_all(only: set[str] | None = None, retries: int = 3) -> dict:
    cfg = get_config()
    raw_dir = path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    session = requests.Session()
    session.headers.update(HEADERS)
    failed = []
    for doc in load_sources():
        doc_id = doc["id"]
        if only and doc_id not in only:
            continue
        if doc_id in manifest and (raw_dir / manifest[doc_id]["file"]).exists():
            continue
        for attempt in range(1, retries + 1):
            try:
                resp = session.get(doc["url"], timeout=60)
                resp.raise_for_status()
                kind = _kind(doc["url"], resp.headers.get("content-type", ""), resp.content)
                file_name = f"{doc_id}.{kind}"
                (raw_dir / file_name).write_bytes(resp.content)
                manifest[doc_id] = {
                    "file": file_name,
                    "url": doc["url"],
                    "title": doc.get("title", ""),
                    "publisher": doc.get("publisher", ""),
                    "bytes": len(resp.content),
                }
                print(f"ok    {doc_id:32s} {kind:4s} {len(resp.content) / 1024:8.0f} KB")
                break
            except requests.RequestException as exc:
                if attempt == retries:
                    print(f"FAIL  {doc_id:32s} {exc}")
                    failed.append(doc_id)
                else:
                    time.sleep(2 * attempt)
        manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"\n{len(manifest)} documents downloaded, {len(failed)} failed")
    return {"downloaded": len(manifest), "failed": failed}


if __name__ == "__main__":
    only = set(sys.argv[1:]) or None
    download_all(only)
