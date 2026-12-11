"""Load config.yaml and apply a few environment-variable overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader so we don't need python-dotenv. Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@lru_cache
def get_config() -> dict:
    _load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

    env = os.environ
    if env.get("LLM_PROVIDER"):
        cfg["llm"]["provider"] = env["LLM_PROVIDER"]
    if env.get("LLM_MODEL"):
        cfg["llm"]["model"] = env["LLM_MODEL"]
    if env.get("OLLAMA_BASE_URL"):
        cfg["llm"]["base_url"] = env["OLLAMA_BASE_URL"]
    if env.get("RETRIEVAL_MODE"):
        cfg["retrieval"]["mode"] = env["RETRIEVAL_MODE"]
    if env.get("CHUNK_SIZE"):
        cfg["chunking"]["size"] = int(env["CHUNK_SIZE"])
    if env.get("RERANK"):
        cfg["retrieval"]["rerank"] = _as_bool(env["RERANK"])
    if env.get("TRACE_PATH"):
        cfg["tracing"]["path"] = env["TRACE_PATH"]
    return cfg


def path(relative: str) -> Path:
    """Resolve a path from config.yaml against the project root."""
    return ROOT / relative
