"""Streamlit UI: a chat page (talks to the FastAPI app) and a Traces page (reads the JSONL log)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.tracing import read_traces  # noqa: E402

API_URL = os.environ.get("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Policy RAG assistant", page_icon="📚", layout="wide")


def render_result(res: dict) -> None:
    status = res["status"]
    if status == "blocked":
        reasons = [f"{g['name']}: {g['reason']}" for g in res["guardrails"] if not g["passed"]]
        st.error(res["answer"])
        st.caption("Blocked by guardrail · " + "; ".join(reasons))
    elif status == "idk":
        st.warning(res["answer"])
    else:
        st.markdown(res["answer"])

    if res["citations"]:
        st.markdown("**Sources**")
        for c in res["citations"]:
            st.markdown(f"[{c['n']}] [{c['title']}]({c['url']}) · page {c['page']}")

    lat = res["latency_ms"]
    cols = st.columns(4)
    cols[0].metric("Total", f"{lat.get('total_ms', 0) / 1000:.2f} s")
    cols[1].metric("Retrieval", f"{lat.get('retrieval_ms', 0):.0f} ms")
    cols[2].metric("Re-rank", f"{lat.get('rerank_ms', 0):.0f} ms")
    cols[3].metric("LLM", f"{lat.get('llm_ms', 0) / 1000:.2f} s")

    if res["chunks"]:
        with st.expander(f"Retrieved chunks ({len(res['chunks'])})", expanded=False):
            for i, ch in enumerate(res["chunks"], start=1):
                scores = ", ".join(
                    f"{k.replace('_score', '')} {ch[k]:.3f}"
                    for k in ("rerank_score", "vector_score", "bm25_score")
                    if ch.get(k) is not None
                )
                st.markdown(f"**[{i}] {ch['title']}** · page {ch['page']} · {scores}")
                st.caption(ch["text"][:600] + ("…" if len(ch["text"]) > 600 else ""))
    with st.expander("Guardrail decisions"):
        st.dataframe(pd.DataFrame(res["guardrails"]), hide_index=True, width="stretch")


def chat_page() -> None:
    st.title("📚 Indian policy assistant")
    st.caption("Answers only from RBI FAQs and Government of India scheme documents, with citations.")
    if "history" not in st.session_state:
        st.session_state.history = []

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            render_result(turn["result"])

    question = st.chat_input("Ask about RBI rules or a government scheme…")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Searching documents and generating an answer…"):
            try:
                resp = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=600)
                resp.raise_for_status()
            except requests.RequestException as exc:
                st.error(f"API error: {exc}. Is `make serve` running?")
                return
            result = resp.json()
            render_result(result)
        st.session_state.history.append({"question": question, "result": result})


def traces_page() -> None:
    st.title("🔎 Traces")
    traces = read_traces(limit=500)
    if not traces:
        st.info("No traces yet. Ask a question first.")
        return
    rows = [
        {
            "time": t["timestamp"][:19].replace("T", " "),
            "status": t["status"],
            "question": t["question"][:80],
            "total s": round(t["latency_ms"].get("total_ms", 0) / 1000, 2),
            "prompt tokens": t.get("prompt_tokens", 0),
            "retries": t.get("retries", 0),
            "blocked by": ", ".join(g["name"] for g in t["guardrails"] if not g["passed"]),
            "pii masked": ", ".join(t.get("pii_masked", [])),
            "trace": t["trace_id"],
        }
        for t in traces
    ]
    df = pd.DataFrame(rows)
    c1, c2, c3 = st.columns(3)
    c1.metric("Requests", len(df))
    c2.metric("Blocked", int((df["status"] == "blocked").sum()))
    answered = df[df["status"] != "blocked"]["total s"]
    c3.metric("p95 latency", f"{answered.quantile(0.95):.1f} s" if len(answered) else "-")
    st.dataframe(df, hide_index=True, width="stretch")

    choice = st.selectbox("Inspect a trace", df["trace"].tolist())
    picked = next(t for t in traces if t["trace_id"] == choice)
    st.json(picked, expanded=False)


page = st.sidebar.radio("Page", ["Chat", "Traces"])
st.sidebar.caption(f"API: {API_URL}")
if page == "Chat":
    chat_page()
else:
    traces_page()
