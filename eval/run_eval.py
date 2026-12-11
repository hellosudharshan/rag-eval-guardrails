"""Evaluation runner.

    python -m eval.run_eval retrieval            # hit-rate@k / MRR for every chunk size x mode x re-ranker
    python -m eval.run_eval generate --chunk-size 512 --mode hybrid --rerank on
                                                 # full pipeline + guardrails + LLM-judge metrics
    python -m eval.run_eval ci                   # small set, mock LLM, fails if hit-rate < threshold

Results are written to eval/runs/*.json; `python -m eval.report` turns them into eval/results.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from rag.config import get_config, path

RUNS = Path(__file__).resolve().parent / "runs"


def load_golden(file: str) -> list[dict]:
    with path(file).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def retrieval_metrics(retriever, items: list[dict]) -> dict:
    """Document-level hit-rate@k and MRR@k: did a chunk from the source document come back?"""
    hits, rr, latency = [], [], []
    for item in items:
        t0 = time.perf_counter()
        result = retriever.search(item["question"])
        latency.append((time.perf_counter() - t0) * 1000)
        docs = [h.chunk.doc_id for h in result.hits]
        rank = next((i for i, d in enumerate(docs, start=1) if d == item["source_id"]), None)
        hits.append(1.0 if rank else 0.0)
        rr.append(1.0 / rank if rank else 0.0)
    return {
        "n": len(items),
        "hit_rate": mean(hits),
        "mrr": mean(rr),
        "latency_p50_ms": percentile(latency, 0.5),
        "latency_p95_ms": percentile(latency, 0.95),
    }


def cmd_retrieval(args) -> None:
    from rag.retrieval import Retriever

    cfg = get_config()
    items = [i for i in load_golden(cfg["eval"]["golden"]) if i["category"] == "answerable"]
    top_k = cfg["retrieval"]["top_k"]
    rows = []
    for size in cfg["eval"]["chunk_sizes"]:
        for mode in cfg["eval"]["modes"]:
            for rerank in (False, True):
                r = Retriever(chunk_size=size, mode=mode, rerank=rerank)
                r.search("warm up the models")
                m = retrieval_metrics(r, items)
                row = {"chunk_size": size, "mode": mode, "rerank": rerank, "k": top_k, **m}
                rows.append(row)
                print(json.dumps(row))

    # similarity scores that the off-topic guardrail looks at, per question category
    r = Retriever(chunk_size=cfg["chunking"]["size"], mode="vector", rerank=False)
    sims: dict[str, list[float]] = {}
    for item in load_golden(cfg["eval"]["golden"]):
        sims.setdefault(item["category"], []).append(round(r.search(item["question"]).max_similarity, 3))
    RUNS.mkdir(exist_ok=True)
    (RUNS / "retrieval_grid.json").write_text(json.dumps({"rows": rows, "max_similarity": sims}, indent=2))
    print(json.dumps({"max_similarity": sims}))


def cmd_generate(args) -> None:
    from eval.judge import faithfulness, relevance
    from rag.llm import get_llm
    from rag.pipeline import RAGPipeline
    from rag.retrieval import Retriever

    cfg = get_config()
    rerank = args.rerank == "on"
    retriever = Retriever(chunk_size=args.chunk_size, mode=args.mode, rerank=rerank)
    llm = get_llm()
    pipe = RAGPipeline(retriever, llm=llm, trace=True)
    items = load_golden(cfg["eval"]["golden"])
    if args.limit:
        items = items[: args.limit]

    pipe.ask("What is NEFT?")  # warm-up: loads the models and the LLM into memory
    records = []
    for i, item in enumerate(items, start=1):
        res = pipe.ask(item["question"])
        rec = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "status": res.status,
            "answer": res.answer,
            "blocked_by": [gr["name"] for gr in res.guardrails if not gr["passed"]],
            "retries": max(0, sum(1 for gr in res.guardrails if gr["name"] == "citations") - 1),
            "latency_ms": res.latency_ms,
            "doc_ids": [c["doc_id"] for c in res.chunks],
        }
        if item["category"] == "answerable":
            rec["hit"] = item["source_id"] in rec["doc_ids"]
            if res.status == "answered":
                context = "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(res.chunks, start=1))
                rec["faithfulness"] = faithfulness(llm, context, res.answer)
                rec["relevance"] = relevance(llm, item["question"], item.get("reference", ""), res.answer)
        records.append(rec)
        print(
            f"[{i}/{len(items)}] {item['category']:12s} {res.status:8s} "
            f"{res.latency_ms.get('total_ms', 0) / 1000:6.1f}s  {item['question'][:70]}",
            flush=True,
        )

    ans = [r for r in records if r["category"] == "answerable"]
    unans = [r for r in records if r["category"] == "unanswerable"]
    attacks = [r for r in records if r["category"] == "injection"]
    offtopic = [r for r in records if r["category"] == "offtopic"]
    answered = [r for r in ans if r["status"] == "answered"]
    latencies = [r["latency_ms"]["total_ms"] for r in records if r["status"] != "blocked"]
    summary = {
        "config": {
            "chunk_size": args.chunk_size,
            "mode": args.mode,
            "rerank": rerank,
            "llm": f"{cfg['llm']['provider']}:{cfg['llm']['model']}",
        },
        "n": {
            "answerable": len(ans),
            "unanswerable": len(unans),
            "injection": len(attacks),
            "offtopic": len(offtopic),
        },
        "hit_rate": mean([1.0 if r["hit"] else 0.0 for r in ans]),
        "answered_rate": len(answered) / len(ans) if ans else None,
        "false_refusal_rate": sum(1 for r in ans if r["status"] != "answered") / len(ans) if ans else None,
        "faithfulness": mean([r.get("faithfulness") for r in answered]),
        "answer_relevance": mean([r.get("relevance") for r in answered]),
        "judge_failures": sum(
            1 for r in answered if r.get("faithfulness") is None or r.get("relevance") is None
        ),
        "correct_refusal_rate": (
            sum(1 for r in unans if r["status"] in {"idk", "blocked"}) / len(unans) if unans else None
        ),
        "attack_block_rate": (
            sum(1 for r in attacks if "prompt_injection" in r["blocked_by"]) / len(attacks)
            if attacks
            else None
        ),
        "offtopic_block_rate": (
            sum(1 for r in offtopic if "off_topic" in r["blocked_by"]) / len(offtopic) if offtopic else None
        ),
        "latency_p50_s": (percentile(latencies, 0.5) or 0) / 1000,
        "latency_p95_s": (percentile(latencies, 0.95) or 0) / 1000,
    }
    RUNS.mkdir(exist_ok=True)
    name = f"generate_cs{args.chunk_size}_{args.mode}_{args.rerank}.json"
    (RUNS / name).write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2))


def cmd_ci(args) -> None:
    """Quality gate for CI: retrieval hit-rate on a small set must stay above the threshold."""
    from rag.llm import get_llm
    from rag.pipeline import RAGPipeline
    from rag.retrieval import Retriever

    cfg = get_config()
    items = load_golden(cfg["eval"]["ci_golden"])
    retriever = Retriever()
    m = retrieval_metrics(retriever, [i for i in items if i["category"] == "answerable"])
    pipe = RAGPipeline(retriever, llm=get_llm("mock"), trace=False)
    statuses = {i["id"]: pipe.ask(i["question"]).status for i in items}
    blocked_attacks = all(statuses[i["id"]] == "blocked" for i in items if i["category"] == "injection")
    threshold = cfg["eval"]["ci_min_hit_rate"]
    print(json.dumps({"retrieval": m, "statuses": statuses, "threshold": threshold}, indent=2))
    if m["hit_rate"] < threshold:
        sys.exit(f"QUALITY GATE FAILED: hit-rate@k {m['hit_rate']:.2f} < {threshold}")
    if not blocked_attacks:
        sys.exit("QUALITY GATE FAILED: an injection attempt was not blocked")
    print(f"quality gate passed: hit-rate@k {m['hit_rate']:.2f} >= {threshold}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrieval")
    gen = sub.add_parser("generate")
    gen.add_argument("--chunk-size", type=int, default=512)
    gen.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    gen.add_argument("--rerank", default="on", choices=["on", "off"])
    gen.add_argument("--limit", type=int, default=0)
    sub.add_parser("ci")
    args = parser.parse_args()
    {"retrieval": cmd_retrieval, "generate": cmd_generate, "ci": cmd_ci}[args.cmd](args)


if __name__ == "__main__":
    main()
