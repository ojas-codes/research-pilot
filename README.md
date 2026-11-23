# ResearchPilot

**Agentic retrieval-augmented generation over private documents.** ResearchPilot answers
questions about a document collection with a tool-using Claude agent. The agent plans its
searches, combines facts across documents, does arithmetic with a calculator tool, and
cites every claim to a specific passage. Answers are checked against what was actually
retrieved, every run is traced, and quality is measured with an evaluation suite.

[![CI](https://github.com/OWNER/research-pilot/actions/workflows/tests.yml/badge.svg)](https://github.com/OWNER/research-pilot/actions)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

![ResearchPilot UI](docs/assistant.png)

## Highlights

| Area | What's implemented |
|---|---|
| **Agent** | Hand-written agent loop on the Claude Messages API: streaming, parallel tool calls, multi-turn memory, a step budget with a forced final answer, recovery from tool errors and malformed tool input, refusal and truncation handling |
| **Retrieval** | Hybrid search: BM25 (implemented from scratch) plus dense embeddings (local ONNX via fastembed), fused with Reciprocal Rank Fusion. Content-hashed embedding cache. Automatic fallback to BM25 |
| **Ingestion** | Markdown, text and PDF. Structure-aware chunking that keeps heading paths and page numbers, so every citation points to a section |
| **Grounding** | Citations are validated against the passages the agent actually retrieved; citations to unseen passages are flagged |
| **Observability** | Per-run traces with LLM and tool spans, latency, token usage (including prompt-cache reads) and cost, stored as JSON Lines and browsable in the UI |
| **Evaluation** | 30-question dataset in 5 categories (factual, multi-hop, numerical, temporal conflict, unanswerable). Retrieval metrics (hit@k, recall@k, MRR, nDCG) and end-to-end metrics graded by an LLM judge with structured outputs. Markdown and JSON reports |
| **Engineering** | `src` layout, typed settings (pydantic-settings), Typer CLI, Streamlit UI, 47 tests (94% coverage, no API key needed), ruff, mypy, pre-commit, GitHub Actions on Python 3.11 and 3.12, Docker |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        F[".md / .txt / .pdf"] --> L[Loaders] --> C[Structure-aware chunker]
    end
    subgraph Retrieval
        C --> B[BM25 index]
        C --> E[Embeddings + cache] --> D[Dense index]
        B --> R[Reciprocal Rank Fusion]
        D --> R
    end
    subgraph Agent
        Q[Question + history] --> M[Claude]
        M -- tool_use --> T[ToolBox<br/>search · read_chunk · list_documents · calculator]
        T -- tool_result --> M
        T --> R
        M --> A[Answer + validated citations]
    end
    A --> TR[(Traces JSONL)]
    A --> EV[Evaluation suite]
```

Each question runs this loop:

1. Claude receives the question, the conversation history and four tool definitions.
2. It calls tools, often several in parallel. Inputs are validated against JSON Schema before anything runs, and invalid input goes back to the model as an error it can fix.
3. Search results come back as passages tagged with `chunk_id` and `Document > Section`.
4. The loop ends when Claude answers. If the step budget runs out, the last call disables tools (`tool_choice: none`) so the user still gets an answer from the evidence gathered so far.
5. Cited `chunk_id`s are checked against the retrieved set, and the run is saved as a trace.

Design decisions and trade-offs are documented in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

```bash
git clone https://github.com/OWNER/research-pilot.git && cd research-pilot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dense,ui,dev]"
cp .env.example .env    # add your ANTHROPIC_API_KEY
```

Start the web UI:

```bash
streamlit run app/streamlit_app.py
```

Or use the CLI:

```bash
rp index                                   # corpus statistics
rp search "battery recall lot" --mode hybrid   # retrieval only, no LLM
rp ask "What do 30 Courier C3 robots cost in 2026 after the volume discount?"
rp chat                                    # multi-turn
rp traces                                  # recent runs: tokens, cost, latency
```

Illustrative CLI session (the exact tool calls vary between runs):

```
$ rp ask "What do 30 Courier C3 robots cost in 2026 after the volume discount?"
  → search_knowledge_base(query='Courier C3 price 2026')
  → search_knowledge_base(query='volume discount 25 units')
  → calculator(expression='30 * 31000 * (1 - 0.20)')
```

Or with Docker:

```bash
docker build -t research-pilot .
docker run -p 8501:8501 -e ANTHROPIC_API_KEY research-pilot
```

To use your own documents, point `RP_DOCS_DIR` (or `--docs`) at a folder, or upload files in the UI.

## The sample corpus

`data/corpus` holds 12 documents (11 Markdown files and 1 PDF) for **Nimbus Robotics**, a fictional
company: product sheets, price lists, an SLA, firmware release notes, an API reference,
incident reports and policies. Because the facts are invented, the model cannot answer from
prior knowledge. The corpus also contains deliberate traps:

- **Conflicting sources**: the 2025 price list and the 2026 price update disagree. The agent should use the newer one and mention the change.
- **Multi-hop facts**: the Lakeside SLA credit needs the incident report (availability 99.1%, 11 robots), the SLA (credit tier) and the 2025 price list ($390/month), giving 11 × 390 × 10% = **$429**.
- **Unanswerable questions**: no drone product and no CEO name appear anywhere in the corpus.

## Evaluation

```bash
rp eval retrieval     # offline: compares bm25, dense and hybrid
rp eval agent         # end-to-end, graded by an LLM judge (uses the API)
rp eval agent --category multi_hop --limit 5
```

**Retrieval** (27 answerable questions, document-level relevance, k = 5):

| Mode | hit@5 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| BM25 | 1.000 | 0.969 | 0.938 | 0.925 |
| Dense | _run `rp eval retrieval`_ | | | |
| Hybrid (RRF) | _run `rp eval retrieval`_ | | | |

**End-to-end agent** (30 questions): run `rp eval agent`. The report in `reports/agent.md`
breaks results down by category: accuracy (LLM judge), strict accuracy, retrieval recall,
citation rate, invalid-citation rate, average tool calls, p50/p95 latency and cost.

The judge scores each answer against an expert reference answer with an explicit rubric
(correct / partially correct / incorrect). Structured outputs guarantee a parseable verdict.
Unanswerable questions count as correct only when the agent abstains.

## Configuration

All settings live in `src/research_pilot/config.py`. Override any of them with an `RP_` environment variable or a `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `RP_MODEL` | `claude-opus-5-5` | Agent model |
| `RP_EFFORT` | `medium` | Reasoning effort (`low` … `max`) |
| `RP_MAX_STEPS` | `8` | Model-call budget per question |
| `RP_RETRIEVAL_MODE` | `hybrid` | `bm25`, `dense` or `hybrid` |
| `RP_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model |
| `RP_CHUNK_SIZE` / `RP_CHUNK_OVERLAP` | `160` / `30` | Chunk size and overlap, in words |
| `RP_TOP_K` | `5` | Default passages per search |

## Project structure

```
src/research_pilot/
├── config.py              typed settings
├── ingestion/             loaders (md, txt, pdf) and structure-aware chunking
├── retrieval/             bm25, dense, hybrid (RRF), knowledge base builder
├── agent/                 agent loop, tools, prompts, tracing and cost
├── evaluation/            dataset schema, metrics, LLM judge, runner, reports
└── cli.py                 Typer CLI (`rp`)
app/streamlit_app.py       web UI: assistant, retrieval lab, traces, evaluation
eval/datasets/             evaluation questions with reference answers
data/corpus/               sample knowledge base
tests/unit/                47 tests; the Claude client is replaced by a scripted fake
```

## Development

```bash
make check     # ruff + mypy + pytest with coverage
make format
```

The tests never call the API: `tests/conftest.py` provides a scripted fake of the streaming
client and a deterministic hash embedder, so CI runs offline in a few seconds.

## Roadmap

- Cross-encoder reranking of fused candidates
- Server-side compaction for long chat sessions
- OpenTelemetry export for traces
- Query rewriting ablation in the eval suite

## License

MIT
