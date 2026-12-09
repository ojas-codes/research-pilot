# ResearchPilot

**Production-grade agentic retrieval-augmented generation over private documents.** ResearchPilot answers
questions about a document collection with a tool-using Claude agent exposed through a **FastAPI REST + SSE
service**, a **Streamlit web UI**, and a **Typer CLI**. The agent executes parallel tool calls, combines
facts across documents, performs exact arithmetic in a sandboxed AST calculator, and verifies every citation
against retrieved passages. An **Offline Demo Mode** lets anyone explore the full retrieval, tool, citation,
and tracing pipeline with zero API key.

[![CI](https://github.com/ojas-codes/research-pilot/actions/workflows/tests.yml/badge.svg)](https://github.com/ojas-codes/research-pilot/actions)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-82%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-91%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

![ResearchPilot UI](docs/assistant.png)

## Highlights

| Area | What's implemented |
|---|---|
| **Agent** | Hand-written streaming loop on the Claude Messages API: concurrent parallel tool execution (`ThreadPoolExecutor`), exponential-backoff retries on transient 429/5xx errors, multi-turn memory, step budget with forced final answer, JSON Schema tool validation, refusal/truncation rollback, and an **Offline Demo Mode** for zero-key demos |
| **Retrieval & Reranking** | Two-stage search: custom BM25 (preserving version numbers `4.2.1` and hyphenated IDs `B-2207`) + local ONNX dense embeddings (`fastembed`, content-hashed cache with integrity checks), fused with Reciprocal Rank Fusion, plus optional cross-encoder reranking (`FastEmbedReranker` with deterministic lexical fallback) |
| **Ingestion** | Markdown, plain text, and PDF with structure-aware chunking that preserves heading paths, page numbers, fenced code blocks, and Markdown tables (repeating table headers on split); `O(1)` neighbor lookup |
| **API & Interfaces** | **FastAPI** backend (`/health`, `/ready`, `/v1/documents`, `/v1/chunks`, `/v1/search`, `/v1/ask`, `/v1/ask/stream` SSE, `/v1/sessions`, `/v1/traces`) with `X-Request-ID` middleware and thread-safe LRU sessions, **Streamlit UI**, and **Typer CLI** (`rp`) |
| **Security & Grounding** | Post-hoc citation verification against retrieved chunks, untrusted-passage prompt-injection boundary with XML attribute escaping, DoS-hardened AST calculator, per-session upload isolation, and Bandit (`ruff S`) security checks |
| **Observability** | Per-run JSONL traces (spans, latency, token usage, prompt-cache reads, USD cost, corrupted-line resilience) plus optional **OpenTelemetry** span export (`RP_OTEL_ENABLED=true`) |
| **Evaluation** | 30-question benchmark across 5 categories (`factual`, `multi_hop`, `numerical`, `temporal`, `unanswerable`), retrieval ablation (BM25 / Dense / Hybrid / Rerank) with **CI regression gates**, and concurrent LLM-as-judge grading |
| **Engineering** | `src` layout, Pydantic v2 settings, 82 offline tests (91% coverage including API & CLI), `ruff` + Bandit security rules, strict `mypy`, GitHub Actions CI + Docker build verification, `docker-compose.yml` |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        F[".md / .txt / .pdf"] --> L[Loaders] --> C[Structure-aware chunker<br/>tables · code · headings]
    end
    subgraph Retrieval
        C --> B[BM25 index]
        C --> E[ONNX embeddings + cache] --> D[Dense index]
        B --> R[Reciprocal Rank Fusion]
        D --> R
        R --> RR[Cross-Encoder Reranker]
    end
    subgraph Interfaces
        API[FastAPI REST + SSE]
        UI[Streamlit UI]
        CLI[Typer CLI]
    end
    subgraph Agent
        API & UI & CLI --> M[ResearchAgent / DemoAgent]
        M -- parallel tool_use --> T[ToolBox<br/>search · read_chunk · list_docs · calculator]
        T --> RR
        T -- verified passages --> M
        M --> A[Answer + verified citations]
    end
    A --> TR[(JSONL Traces + OpenTelemetry)]
    A --> EV[Eval Suite + CI Gates]
```

Each question runs this loop:

1. Claude receives the question, conversation history, untrusted-data security boundary, and four JSON-Schema-validated tool definitions.
2. Independent `tool_use` calls execute **concurrently** via a thread pool and return in deterministic order inside one `user` message. Invalid inputs return as `is_error` so the model self-corrects.
3. Transient 429/5xx/connection failures retry automatically with exponential backoff; refusals and unrecoverable errors roll back conversation history cleanly.
4. If the step budget runs out, the final turn disables tools (`tool_choice: none`) so the user still gets a grounded answer.
5. Cited `chunk_id`s are verified against retrieved passages, and the full span trace is written to JSONL (and optionally OpenTelemetry).

Design trade-offs and security boundaries are documented in [docs/DESIGN.md](docs/DESIGN.md) and [SECURITY.md](SECURITY.md).

## Quick start

```bash
git clone https://github.com/ojas-codes/research-pilot.git && cd research-pilot
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[api,dense,ui,dev]"
cp .env.example .env    # optional: add ANTHROPIC_API_KEY (or use Offline Demo Mode!)
```

### Try immediately with zero API key (Offline Demo Mode)

```bash
# CLI (extractive grounded answers + real retrieval & calculator tools)
rp ask "What caused the Lakeside General outage?" --demo

# Web UI (auto-enables Offline Demo Mode when ANTHROPIC_API_KEY is unset)
streamlit run app/streamlit_app.py

# FastAPI REST + SSE server (interactive OpenAPI docs at http://localhost:8000/docs)
rp serve --port 8000 --demo
```

### FastAPI REST & SSE API

```bash
rp serve --port 8000
```

```bash
# Health & corpus readiness
curl http://localhost:8000/health

# Hybrid search (with per-retriever rank explainability)
curl -X POST http://localhost:8000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "battery recall lot B-2207", "top_k": 3, "mode": "hybrid"}'

# Multi-turn question answering with verified citations
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How long does a Courier C3 run on one charge?", "session_id": "demo-1"}'

# Real-time Server-Sent Events stream (tool_call, tool_result, text_delta, completed)
curl -N -X POST http://localhost:8000/v1/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What caused the Lakeside General outage?"}'
```

### CLI

```bash
rp index                                         # corpus statistics
rp search "battery recall lot B-2207" --mode hybrid   # retrieval only, no LLM
rp ask "What do 30 Courier C3 robots cost in 2026 after the volume discount?"
rp chat                                          # multi-turn interactive chat
rp traces                                        # recent runs: tokens, cost, latency
```

### Docker & Docker Compose

Run both the **FastAPI backend** (`:8000`) and **Streamlit UI** (`:8501`) with shared embedding cache and trace volumes:

```bash
docker compose up --build
```

Or build the single container image:

```bash
docker build -t research-pilot .
docker run -p 8501:8501 -e ANTHROPIC_API_KEY research-pilot
```

To use your own documents, set `RP_DOCS_DIR` (or pass `--docs`), or upload `.md` / `.txt` / `.pdf` files in the UI.

## The sample corpus

`data/corpus` holds 12 documents (11 Markdown files and 1 PDF) for **Nimbus Robotics**, a fictional
company: product sheets, price lists, an SLA, firmware release notes, an API reference, incident
reports, and policies. Because the facts are invented, the model cannot rely on parametric memory.
The corpus includes deliberate evaluation traps:

- **Conflicting sources**: the 2025 price list and 2026 price update disagree. The agent should prefer the newer source and note the change.
- **Multi-hop facts**: the Lakeside SLA credit requires combining the incident report (99.1% availability, 11 robots), the SLA (10% credit tier), and the 2025 price list (\$390/month) → `11 * 390 * 0.10 = $429`.
- **Unanswerable questions**: no drone product, rupee price, or CEO name appears in the corpus.

## Evaluation & Benchmarks

```bash
# Offline retrieval benchmark across BM25, Dense, Hybrid (RRF), and Cross-Encoder Rerank + CI gates
rp eval retrieval --mode hybrid --rerank --min-hit 0.95 --min-recall 0.90 --min-mrr 0.85

# End-to-end agent evaluation with LLM-as-judge (concurrent workers)
rp eval agent --workers 4
rp eval agent --category multi_hop --limit 5
```

**Retrieval ablation** (27 answerable questions, document-level relevance, k = 5; full output in [reports/retrieval.md](reports/retrieval.md)):

| Mode | hit@5 | recall@5 | MRR | nDCG@5 | Notes |
|---|---:|---:|---:|---:|---|
| BM25 (custom tokenizer) | 1.000 | 0.969 | **0.938** | **0.925** | Strongest MRR on exact technical IDs (`B-2207`, `4.2.0`, `NIM-2`) |
| Dense (`bge-small-en-v1.5`) | 0.963 | 0.963 | 0.827 | 0.850 | Handles paraphrases, softer on exact product/lot codes |
| **Hybrid (RRF, k=60)** | **1.000** | **1.000** | 0.883 | 0.903 | Perfect recall@5 — combines lexical precision with semantic coverage |
| Hybrid + Cross-Encoder Rerank (`ms-marco-MiniLM-L-6-v2`) | 0.963 | 0.951 | 0.914 | 0.906 | Boosts hybrid MRR (+0.031) and nDCG@5 by sharpening top-1 ranking |

**Key empirical takeaway:** Hybrid RRF eliminates single-retriever blind spots (1.000 recall@5), making it the optimal default for an agent that synthesizes multi-document answers, while cross-encoder reranking sharpens top-1 precision (+0.031 MRR over hybrid) when single-passage precision matters most.

## Configuration

All settings are typed in [src/research_pilot/config.py](src/research_pilot/config.py). Override via `RP_` environment variables or `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `RP_MODEL` | `claude-opus-5-5` | Agent model |
| `RP_EFFORT` | `medium` | Reasoning effort (`low` … `max`) |
| `RP_MAX_STEPS` | `8` | Model-call budget per question |
| `RP_MAX_RETRIES` | `3` | Exponential-backoff retries on transient 429/5xx errors |
| `RP_TOOL_WORKERS` | `4` | Thread pool size for concurrent tool execution |
| `RP_RETRIEVAL_MODE` | `hybrid` | `bm25`, `dense`, `hybrid`, or `rerank` |
| `RP_RERANK_ENABLED` | `false` | Register second-stage cross-encoder reranker |
| `RP_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local ONNX fastembed model |
| `RP_CHUNK_SIZE` / `RP_CHUNK_OVERLAP` | `160` / `30` | Chunk size and overlap, in words |
| `RP_OTEL_ENABLED` | `false` | Emit OpenTelemetry spans for agent, LLM, and tool calls |
| `RP_DEMO_MODE` | `false` | Force offline extractive demo mode (zero API calls) |

## Project structure

```text
src/research_pilot/
├── config.py              typed Pydantic v2 settings
├── ingestion/             loaders (md, txt, pdf) and table/code-aware chunking
├── retrieval/             bm25, dense, hybrid (RRF), cross-encoder reranker, KB index
├── agent/                 streaming agent loop, parallel tools, prompts, tracing + OTel, demo mode
├── api/                   FastAPI REST + SSE service, Pydantic schemas, LRU session store
├── evaluation/            dataset schema, IR metrics, LLM judge, concurrent runner, reports
└── cli.py                 Typer CLI (`rp`)
app/streamlit_app.py       web UI: assistant, retrieval lab, traces, evaluation charts
eval/datasets/             30-case benchmark dataset with expert reference answers
data/corpus/               sample knowledge base (Nimbus Robotics)
reports/                   generated retrieval benchmark reports (Markdown + JSON)
tests/unit/                82 offline tests (91% coverage); scripted Claude fake + FastAPI TestClient
```

## Development

```bash
make check           # ruff lint + security + mypy + pytest (>= 85% coverage gate)
make eval-retrieval  # offline retrieval benchmark + regression gate
make format          # auto-format with ruff
make api             # start FastAPI server on :8000
make app             # start Streamlit UI on :8501
```

Tests never call external APIs: [tests/conftest.py](tests/conftest.py) provides a scripted streaming client (`FakeClaude`) and deterministic hash embedder (`HashEmbedder`), so the full 82-test suite runs offline in ~12 seconds.

## Roadmap

- Persistent vector database backend (Qdrant / pgvector) for multi-million-chunk corpora
- Server-side conversation compaction for very long chat sessions
- Query rewriting & HyDE ablation in the evaluation suite
- Prometheus `/metrics` endpoint alongside OpenTelemetry spans

## License

MIT — see [LICENSE](LICENSE). Contributing guidelines in [CONTRIBUTING.md](CONTRIBUTING.md).
