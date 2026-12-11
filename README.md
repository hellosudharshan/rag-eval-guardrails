# rag-eval-guardrails

[![CI](https://github.com/hellosudharshan/rag-eval-guardrails/actions/workflows/ci.yml/badge.svg)](https://github.com/hellosudharshan/rag-eval-guardrails/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A question-answering assistant over **Indian public-policy documents**: 79 RBI FAQ pages and 27 Government of
India scheme documents (PM-KISAN, PMAY-U 2.0, PM-JAY, MUDRA, Stand-Up India, PM SVANidhi, Jan Dhan, Jan Suraksha
and Atal Pension). It uses hybrid search with re-ranking and answers **only from cited sources**. It measures its own
quality on a golden test set, compares design choices with real numbers, blocks unsafe input and output, and traces
every request.

Everything runs **locally at zero cost**: Ollama (`qwen2.5:3b`), local embeddings (`BAAI/bge-small-en-v1.5`) and a
local cross-encoder re-ranker (`BAAI/bge-reranker-base`). No API key, no cloud, no sign-up.

## The problem

Public scheme rules and RBI FAQs are spread across hundreds of pages and PDFs. A plain LLM will happily invent an
eligibility rule or a limit. This project answers from the documents only, shows exactly where each answer comes
from, says "I don't know" when the documents don't cover the question, and proves how well that works with numbers.

## Architecture

```mermaid
flowchart LR
    D[106 public docs<br/>RBI FAQs + scheme PDFs] --> P[Parse PDF/HTML<br/>title, URL, page]
    P --> C[Chunking<br/>size + overlap]
    C --> V[(FAISS<br/>bge-small vectors)]
    C --> B[(BM25<br/>keyword index)]
    Q[Question] --> G1{Input guardrails<br/>PII mask, injection,<br/>length}
    G1 -- blocked --> R1[Polite refusal + trace]
    G1 --> V & B
    V & B --> F[Reciprocal rank fusion]
    F --> RR[Cross-encoder re-ranker]
    RR --> G2{Off-topic check}
    G2 -- blocked --> R1
    G2 --> L[Local LLM<br/>Ollama qwen2.5:3b]
    L --> G3{Output checks<br/>citations, JSON}
    G3 -- fail --> L2[Retry once] --> G3
    G3 -- still failing --> IDK[I don't know]
    G3 --> A[Answer + clickable citations]
    A --> T[(Trace: JSONL / Langfuse)]
    IDK --> T
```

| Stage | File |
|---|---|
| Download the public documents listed in `config/sources.yaml` | `rag/download.py` |
| PDF/HTML to clean text with title, source URL and page | `rag/parse.py` |
| Sentence-aware chunking with token size and overlap | `rag/chunking.py` |
| FAISS vector index + BM25 index per chunk size | `rag/index.py` |
| Vector / BM25 / hybrid (RRF) retrieval + optional re-ranker | `rag/retrieval.py` |
| Grounded prompt, citation parsing | `rag/answer.py` |
| Ollama (default), mock (CI), optional hosted providers | `rag/llm.py` |
| Guardrails: injection, off-topic, PII masking, citation and JSON checks | `rag/guardrails.py` |
| The whole request flow, retries, trace | `rag/pipeline.py`, `rag/tracing.py` |
| FastAPI `POST /ask`, `POST /ingest`, `GET /health` | `rag/api.py` |
| Streamlit chat + Traces page | `ui/app.py` |
| Golden set, metrics, LLM judge, experiment report | `eval/` |

## Run it in 3 commands

Needs Python 3.12, `make` and [Ollama](https://ollama.com) with `ollama pull qwen2.5:3b`.

```bash
make setup                 # virtual env + pinned dependencies
make data ingest           # download 106 public documents, parse, chunk, build indexes
make serve & make ui       # API on :8000, chat UI on http://localhost:8501
```

Other targets: `make eval` (full experiment grid), `make test`, `make lint`. Copy `.env.example` to `.env` to
change the model or switch on the optional hosted provider or Langfuse. On Windows without `make`, run the commands
inside the Makefile directly.

`curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question": "What is the minimum amount for RTGS?"}'`
returns the answer, its citations, the retrieved chunks with scores, every guardrail decision and the latency
breakdown. Add `"format": "json"` for structured output.

## Screenshots

| Answer with citations, scores and latency | Blocked injection attempt |
|---|---|
| ![answer](docs/images/ui_answer.png) | ![blocked](docs/images/ui_blocked.png) |

Traces page: every request with status, latency, guardrail decisions and masked PII.

![traces](docs/images/ui_traces.png)

## Evaluation

The golden set (`eval/golden.jsonl`) has 53 questions written from the parsed documents: 35 answerable (each with
a reference answer and source document), 10 unanswerable, 5 prompt-injection attempts and 3 off-topic questions.
Full tables: [`eval/results.md`](eval/results.md). These are the real numbers from one run, including the weak ones.

**End-to-end (local qwen2.5:3b, hybrid search + re-ranker):**

| Chunk size | Hit-rate@5 | Answered | Faithfulness* | Relevance* | Correct "I don't know" | Attacks blocked | Off-topic blocked | p50 / p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 256 | 97% | 89% | 0.69 | 0.35 | 100% | 100% | 100% | 40.8 s / 54.2 s |
| 512 | 97% | 63% | 0.89 | 0.39 | 100% | 100% | 100% | 45.1 s / 56.4 s |

**Retrieval only (35 answerable questions):**

![experiments](docs/images/experiments.png)

| Chunk size | Vector | BM25 | Hybrid | Hybrid + re-ranker | Re-ranker latency (p50) |
|---:|---:|---:|---:|---:|---:|
| 256 | 94% / 0.80 | 94% / 0.85 | 94% / 0.83 | 97% / 0.87 | 7.2 s |
| 512 | 100% / 0.85 | 97% / 0.90 | 94% / 0.90 | 97% / 0.89 | 12.1 s |
| 1024 | 100% / 0.87 | 97% / 0.91 | 97% / 0.91 | 97% / 0.86 | 12.1 s |

Cells are hit-rate@5 / MRR@5 at document level: did a chunk from the right document come back in the top 5?

\* **Which numbers come from a judge model.** Faithfulness (the share of answer claims supported by the retrieved
context) and relevance (1–5 against the reference answer, scaled to 0–1) are scored by the same local qwen2.5:3b,
only on answered questions. A 3B judge is noisy and biased toward its own style, and it rates terse answers low on
relevance even when they are correct. Treat these as rough signals. Hit-rate, MRR, refusal rate, block rate and
latency are computed directly, with no judge.

### What I learned

- **Smaller chunks answered more, but less faithfully.** 256-token chunks answered 89% of answerable questions
  against 63% for 512, but judged faithfulness fell from 0.89 to 0.69. Smaller chunks give the model more, narrower
  snippets to combine, and it combines them less carefully. 1024-token chunks are a trap with this embedder: 440 of
  691 chunks are longer than bge-small's 512-token limit, so their tails are never embedded.
- **Hybrid search did not beat vector-only on this set.** At 512 tokens, vector-only reached 100% hit-rate and
  hybrid 94%. BM25 and hybrid did rank the right document higher (MRR 0.90 against 0.85). With 35 mostly
  well-worded questions, one question moves hit-rate by 2.9 points, so the set is too small and too easy to separate
  these modes. The next step is harder, paraphrased questions.
- **The re-ranker cost more than it gave.** It moved hit-rate by at most one question and added 7–12 s per query
  on CPU (20 candidates through bge-reranker-base). On a laptop, I'd turn it off or re-rank only 5–10 candidates.
- **Guardrails need tuning with real model outputs.** Checking citations per sentence turned every answer into a
  refusal, because the 3B model often cites once per paragraph, and a split at "Rs." looked like a sentence without
  a citation. Logging the raw outputs in the trace showed this. Checking per paragraph fixed it. All 13
  false refusals at 512 tokens (37%) failed the citation check on the first try; on the retry the model said
  "I don't know" instead of adding citations. Retrieval had found the right document for 12 of the 13. It is a safe
  failure, but the main thing to improve next.

## Guardrails

| Guardrail | How | Where |
|---|---|---|
| Prompt injection | Regex patterns for overriding instructions, extracting the system prompt, role hijacks, chat-template tokens, bypass requests | `check_injection` |
| Off-topic | Refuses if no chunk has cosine similarity ≥ 0.60 with the question (threshold set from the measured distributions in `eval/results.md`) | `check_on_topic` |
| PII (India) | Masks Aadhaar (with Verhoeff checksum), PAN (holder-type letter), +91 phone numbers and emails before retrieval, the LLM and logs | `mask_pii` |
| Citations | Every paragraph must cite an existing source `[n]`. Sentence level is available in config | `check_citations` |
| Structured output | `format: "json"` must parse and have a valid `answer` and `citations` | `check_json_answer` |
| Fallback | One retry that shows the model its previous answer, then "I don't know based on the provided documents." | `rag/pipeline.py` |

Each guardrail is a small pure function with unit tests, and every block is logged with its reason and written to
the trace.

## Observability

Every request is appended to `data/traces.jsonl` with these fields:
- question (PII masked)
- retrieval settings
- retrieved chunk IDs and their vector, BM25 and re-rank scores
- prompt and completion token counts
- per-stage latency
- every guardrail decision
- retries and the raw model outputs
- the final answer

The Streamlit **Traces** page browses this file. Optional self-hosted Langfuse: run
`docker compose --profile langfuse up -d` and set `LANGFUSE_ENABLED=true` (no Langfuse cloud account). The export
code is in `rag/tracing.py`, but the end-to-end check in CI could not confirm that traces arrived, so treat it as
experimental.

## Engineering

- `make test`: 62 pytest tests for chunking, RRF fusion, each guardrail, PII masking, parsing and the API, with a
  mock LLM, so no models are needed.
- **CI** (`.github/workflows/ci.yml`): ruff, pytest, then a quality gate. It downloads the documents, builds the
  index and runs a 9-question eval with the mock LLM. It **fails if retrieval hit-rate@5 drops below 0.8** (set in
  `config.yaml`) or if an injection attempt gets through. The last run scored 0.88.
- **End-to-end** (`.github/workflows/e2e.yml`, manual): real documents, Ollama on a free runner, the experiment
  grid, the API/UI demo and screenshots.
- `Dockerfile` for the API. `docker-compose.yml` runs it against Ollama on the host.

## Limitations

- **Small local model.** qwen2.5:3b on CPU takes about 45 s per answer and often forgets citations, which causes
  most false refusals. `llama3.1:8b` (16 GB RAM) or a GPU would help a lot.
- **Judge-model bias.** Faithfulness and relevance come from the same 3B model. They are not ground truth.
- **Small golden set.** 53 questions, written by one person, mostly phrased close to the source text. One question
  is 2.9 points of hit-rate.
- **English only.** Hindi and Tamil questions and documents are not handled.
- **Off-topic threshold.** Similarity is a blunt tool: unanswerable in-domain questions (0.63–0.73) sit close to
  injection attempts (0.56–0.68). The regex injection check is the real defence, and it can be evaded by paraphrasing.
- **Documents.** 106 documents. Some official PDF hosts refused automated downloads, so those schemes are covered
  by PIB documents instead.

## Next steps

- Multilingual: Hindi/Tamil questions with a multilingual embedder (e.g. bge-m3)
- A bigger, harder golden set with paraphrased and multi-hop questions
- A semantic cache for repeated questions
- Deploy on my Kubernetes platform ([k8s-mlops-platform](https://github.com/hellosudharshan/k8s-mlops-platform))
  with the trace metrics in Grafana

## License

MIT
