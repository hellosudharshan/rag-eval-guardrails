"""Trace every request to a local JSONL file, and optionally to a self-hosted Langfuse.

The JSONL file is the source of truth (the UI's Traces page reads it). Langfuse is off
unless LANGFUSE_ENABLED=true; any Langfuse error is logged and ignored.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import requests

from rag.config import get_config, path

log = logging.getLogger("tracing")
_lock = threading.Lock()


def trace_path() -> Path:
    return path(get_config()["tracing"]["path"])


def write_trace(record: dict) -> None:
    p = trace_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with _lock, p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if os.environ.get("LANGFUSE_ENABLED", "false").lower() == "true":
        _send_to_langfuse(record)


def read_traces(limit: int = 200) -> list[dict]:
    p = trace_path()
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines) if line.strip()]


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _send_to_langfuse(record: dict) -> None:
    """Send one trace + one generation through Langfuse's public ingestion API."""
    host = os.environ.get("LANGFUSE_HOST", "http://localhost:3000").rstrip("/")
    public, secret = os.environ.get("LANGFUSE_PUBLIC_KEY", ""), os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not (public and secret):
        log.warning("LANGFUSE_ENABLED=true but keys are missing; skipping")
        return
    auth = base64.b64encode(f"{public}:{secret}".encode()).decode()
    ts = record["timestamp"]
    batch = [
        {
            "id": record["trace_id"] + "-t",
            "type": "trace-create",
            "timestamp": ts,
            "body": {
                "id": record["trace_id"],
                "name": "ask",
                "input": record["question"],
                "output": record["answer"],
                "metadata": {
                    "status": record["status"],
                    "guardrails": record["guardrails"],
                    "retrieval": record["retrieval"],
                    "latency_ms": record["latency_ms"],
                },
            },
        },
        {
            "id": record["trace_id"] + "-g",
            "type": "generation-create",
            "timestamp": ts,
            "body": {
                "traceId": record["trace_id"],
                "name": "llm",
                "model": record.get("model"),
                "usage": {
                    "input": record.get("prompt_tokens", 0),
                    "output": record.get("completion_tokens", 0),
                },
            },
        },
    ]
    try:
        requests.post(
            f"{host}/api/public/ingestion",
            json={"batch": batch},
            headers={"Authorization": f"Basic {auth}"},
            timeout=5,
        )
    except requests.RequestException as exc:
        log.warning("langfuse export failed: %s", exc)
