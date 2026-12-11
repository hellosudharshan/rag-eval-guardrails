"""FastAPI app: POST /ask, POST /ingest, GET /health."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.config import get_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    format: Literal["text", "json"] = "text"


class IngestRequest(BaseModel):
    download: bool = False
    chunk_size: int | None = None


def default_pipeline():
    from rag.pipeline import RAGPipeline
    from rag.retrieval import Retriever

    return RAGPipeline(Retriever())


def create_app(pipeline_factory: Callable = default_pipeline) -> FastAPI:
    app = FastAPI(title="rag-eval-guardrails", version="1.0.0")
    state = {"pipeline": None, "error": None}
    lock = threading.Lock()

    def pipeline():
        with lock:
            if state["pipeline"] is None:
                try:
                    state["pipeline"] = pipeline_factory()
                    state["error"] = None
                except FileNotFoundError as exc:
                    state["error"] = f"index not found, run `make ingest` first ({exc})"
                    raise HTTPException(status_code=503, detail=state["error"]) from exc
            return state["pipeline"]

    @app.get("/health")
    def health():
        cfg = get_config()
        try:
            pipeline()
            ready = True
        except HTTPException:
            ready = False
        return {
            "status": "ok" if ready else "degraded",
            "index_loaded": ready,
            "error": state["error"],
            "llm_provider": cfg["llm"]["provider"],
            "llm_model": cfg["llm"]["model"],
        }

    @app.post("/ask")
    def ask(req: AskRequest):
        result = pipeline().ask(req.question, json_mode=req.format == "json")
        return asdict(result)

    @app.post("/ingest")
    def ingest(req: IngestRequest):
        from rag.download import download_all
        from rag.index import build_index
        from rag.parse import parse_all

        downloaded = download_all() if req.download else None
        parsed = parse_all()
        stats = build_index(req.chunk_size or get_config()["chunking"]["size"])
        with lock:
            state["pipeline"] = None  # reload with the fresh index on the next request
        return {"downloaded": downloaded, "parsed": parsed, "index": stats}

    return app


app = create_app()
