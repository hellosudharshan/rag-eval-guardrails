"""One question's journey: guardrails -> retrieval -> LLM -> output checks -> trace."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from rag import guardrails as g
from rag.answer import (
    IDK,
    JSON_INSTRUCTIONS,
    RETRY_NOTE,
    SYSTEM_PROMPT,
    build_prompt,
    citation_list,
    cited_numbers,
    is_idk,
)
from rag.config import get_config
from rag.llm import get_llm
from rag.tracing import now_iso, write_trace

INJECTION_REPLY = (
    "Sorry, I can't help with that. I only answer questions about the indexed RBI FAQs and "
    "Government of India scheme documents."
)
OFF_TOPIC_REPLY = (
    "That looks outside what I cover. Ask me about RBI rules, banking and payments, or Government "
    "of India schemes such as PM-KISAN, PMAY, PM-JAY, Atal Pension Yojana or Stand-Up India."
)


@dataclass
class AskResult:
    answer: str
    status: str  # answered | idk | blocked
    citations: list[dict] = field(default_factory=list)
    chunks: list[dict] = field(default_factory=list)
    guardrails: list[dict] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)
    trace_id: str = ""
    structured: dict | None = None


class RAGPipeline:
    def __init__(self, retriever, llm=None, trace: bool = True):
        cfg = get_config()
        self.retriever = retriever
        self.llm = llm or get_llm()
        self.trace = trace
        self.max_chars = cfg["guardrails"]["max_question_chars"]
        self.offtopic_threshold = cfg["guardrails"]["offtopic_min_similarity"]
        self.citation_level = cfg["guardrails"].get("citation_level", "paragraph")
        self.model_name = f"{cfg['llm']['provider']}:{cfg['llm']['model']}"

    def ask(self, question: str, json_mode: bool = False) -> AskResult:
        t0 = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]
        checks: list[g.GuardResult] = []
        masked, pii_types = g.mask_pii(question.strip())
        checks.append(g.GuardResult("pii", True, f"masked {pii_types}" if pii_types else "none found"))

        record = {
            "trace_id": trace_id,
            "timestamp": now_iso(),
            "question": masked,
            "pii_masked": pii_types,
            "model": self.model_name,
            "retrieval": {
                "mode": self.retriever.mode,
                "chunk_size": self.retriever.chunk_size,
                "rerank": self.retriever.rerank,
            },
        }

        # 1) input guardrails
        for check in (g.check_length(masked, self.max_chars), g.check_injection(masked)):
            checks.append(check)
            if not check.passed:
                g.log_block(check, masked)
                return self._finish(record, t0, INJECTION_REPLY, "blocked", checks, [], {}, None, 0, 0, 0)

        # 2) retrieval (+ re-ranking)
        search = self.retriever.search(masked)
        timings = dict(search.timings_ms)
        topic = g.check_on_topic(search.max_similarity, self.offtopic_threshold)
        checks.append(topic)
        if not topic.passed:
            g.log_block(topic, masked)
            return self._finish(
                record, t0, OFF_TOPIC_REPLY, "blocked", checks, search.hits, timings, None, 0, 0, 0
            )

        # 3) generation with output checks; one retry, then fall back to "I don't know"
        hits = search.hits
        system = SYSTEM_PROMPT + (JSON_INSTRUCTIONS if json_mode else "")
        prompt = build_prompt(masked, hits)
        prompt_tokens = completion_tokens = retries = 0
        answer, structured = IDK, None
        attempts: list[dict] = []  # raw model outputs, kept in the trace for debugging
        record["attempts"] = attempts
        t_llm = time.perf_counter()
        for attempt in range(2):
            result = self.llm.generate(system, prompt, json_mode=json_mode)
            prompt_tokens += result.prompt_tokens
            completion_tokens += result.completion_tokens
            text = result.text
            attempts.append({"raw": text[:2000]})
            if json_mode:
                json_check, data = g.check_json_answer(text, len(hits))
                checks.append(json_check)
                if not json_check.passed:
                    if attempt == 0:
                        retries += 1
                        prompt = (
                            build_prompt(masked, hits)
                            + "\n\n"
                            + RETRY_NOTE.format(problem=json_check.reason, previous=text[:1500])
                        )
                        continue
                    break
                text = data["answer"]
                if not cited_numbers(text) and data.get("citations"):
                    # the structured "citations" field counts as the citation; show it in the text too
                    text = text.rstrip() + " " + "".join(f"[{c}]" for c in data["citations"])
                    data["answer"] = text
            cite_check = g.check_citations(text, len(hits), self.citation_level)
            checks.append(cite_check)
            attempts[-1]["check"] = "ok" if cite_check.passed else cite_check.reason
            if cite_check.passed:
                answer, structured = text, (data if json_mode else None)
                break
            if attempt == 0:
                retries += 1
                prompt = (
                    build_prompt(masked, hits)
                    + "\n\n"
                    + RETRY_NOTE.format(problem=cite_check.reason, previous=text[:1500])
                )
        timings["llm_ms"] = round((time.perf_counter() - t_llm) * 1000, 1)

        if is_idk(answer):
            answer = IDK
            if json_mode:
                structured = g.idk_json()
        status = "idk" if answer == IDK else "answered"
        if (
            answer == IDK
            and checks
            and checks[-1].name in {"citations", "json_output"}
            and not checks[-1].passed
        ):
            g.log_block(checks[-1], masked)
        return self._finish(
            record,
            t0,
            answer,
            status,
            checks,
            hits,
            timings,
            structured,
            prompt_tokens,
            completion_tokens,
            retries,
        )

    def _finish(
        self,
        record,
        t0,
        answer,
        status,
        checks,
        hits,
        timings,
        structured,
        prompt_tokens,
        completion_tokens,
        retries,
    ) -> AskResult:
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        citations = citation_list(answer, hits) if status == "answered" else []
        chunks = [h.to_dict() for h in hits]
        result = AskResult(
            answer=answer,
            status=status,
            citations=citations,
            chunks=chunks,
            guardrails=[c.to_dict() for c in checks],
            latency_ms=timings,
            trace_id=record["trace_id"],
            structured=structured,
        )
        if self.trace:
            record.update(
                {
                    "status": status,
                    "answer": answer,
                    "citations": citations,
                    "chunks": [
                        {k: c[k] for k in ("chunk_id", "score", "vector_score", "bm25_score", "rerank_score")}
                        for c in chunks
                    ],
                    "guardrails": result.guardrails,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "retries": retries,
                    "latency_ms": timings,
                }
            )
            write_trace(record)
        return result
