# Design notes

## Why an agent instead of single-shot RAG

Single-shot RAG retrieves once with the user's wording and hopes the passages contain
everything. Many real questions fail that test:

- **Multi-hop**: "What was Lakeside's SLA credit in dollars?" needs three documents, and the second search depends on what the first one found.
- **Arithmetic**: discounts and totals need exact computation, not mental math.
- **Vocabulary mismatch**: if the first query misses, the agent can rephrase.

The cost is latency and tokens. The trade-off is measured in the eval report (average tool
calls, p50/p95 latency, cost per question) instead of assumed.

## Hand-written loop

The loop in `agent/core.py` makes every failure and control-flow path explicit:

| Situation | Handling |
|---|---|
| Parallel tool calls | Independent `tool_use` blocks execute concurrently via `ThreadPoolExecutor`; all results return in one `user` message in deterministic order, matched by `tool_use_id` |
| Invalid tool input | Validated with Draft 2020-12 JSON Schema; returned as `is_error` so the model corrects itself |
| Unparseable streamed tool JSON | The turn is re-issued, at most twice |
| Transient API errors (429 / 5xx / timeout) | Exponential backoff retry (`RP_MAX_RETRIES`, `RP_RETRY_BASE_DELAY_S`); 4xx client/auth errors fail fast without retrying |
| Step budget reached | The final call sets `tool_choice: none`, forcing an answer from the evidence so far |
| `max_tokens` during a tool call | The truncated call is never executed |
| Refusal | Conversation rolled back; the request uses server-side model fallback first |
| Unrecoverable API error | Conversation rolled back so the session stays valid |

Assistant turns are stored exactly as returned, including thinking blocks, which the API
requires when the history is replayed for follow-up questions.

## Retrieval and reranking

**BM25 from scratch.** The tokenizer keeps version strings like `4.2.1` and hyphenated IDs like
`B-2207`, `IR-2025-11`, and `NIM-2.1` intact, because in technical corpora exact identifiers carry
most of the signal. Titles and section headings are indexed with the chunk text.

**Dense retrieval.** Local ONNX embeddings (fastembed, `bge-small-en-v1.5`), so no extra API
or GPU is needed. Embeddings are cached under a hash of the model name and every chunk's
content, with shape and integrity validation on load: unchanged corpora load instantly, and any
edit or corrupted cache file automatically rebuilds cleanly.

**Fusion.** Reciprocal Rank Fusion (`k = 60`) combines rankings without calibrating scores
across retrievers. Each fused result records its per-retriever ranks, which the Retrieval Lab
and `/v1/search` API expose.

**Second-stage reranking.** `RerankingRetriever` retrieves a wider candidate pool (`RP_RERANK_CANDIDATES`)
from the hybrid retriever and re-scores pairs with a cross-encoder (`FastEmbedReranker` via ONNX),
falling back automatically to a zero-dependency `LexicalCrossReranker` (term coverage, ordered bigram
proximity, heading match, and reciprocal-rank prior) when ONNX models are unavailable.

**Chunking.** Chunks never cross a heading or page boundary, so every chunk has a precise
citation label (`Document > Section` or `p. N`). Markdown tables and fenced code blocks preserve
their line structure instead of being flattened onto one line; oversized tables split on row
boundaries while repeating the header row. Prose paragraphs pack to ~160 words with a 30-word overlap.
Chunks are pre-indexed by `doc_id` for `O(1)` neighbor lookup.

## Security and grounding

- **Citation verification:** The model must cite `[chunk_id]`. After each run the cited IDs are
  compared with the IDs the model actually received from tools. Unseen IDs are reported as
  `invalid_citations` and tracked as a metric, catching fabricated citations without a second LLM call.
- **Prompt-injection boundary:** Retrieved chunks are wrapped in `<passage>` tags with escaped XML
  attributes, and the system prompt explicitly marks them as untrusted reference data whose embedded
  instructions must be ignored.
- **Sandboxed calculator:** `safe_eval()` walks a strict AST allowlist with expression length, node
  count, exponent, and finite-magnitude guards to prevent code execution and CPU/memory DoS.

## Service architecture & Offline Demo Mode

- **FastAPI REST & SSE service (`research_pilot.api`):** Exposes `/health`, `/ready`, `/v1/documents`,
  `/v1/chunks/{id}`, `/v1/search`, `/v1/ask`, `/v1/ask/stream` (Server-Sent Events), and `/v1/traces`.
  Includes `X-Request-ID` propagation, latency headers, and a thread-safe bounded LRU `SessionStore`
  to prevent unbounded memory growth.
- **Offline Demo Mode (`DemoResearchAgent`):** Implements the identical streaming `AgentEvent`
  interface using real `ToolBox` retrieval and calculator calls with extractive citations and zero
  API calls—allowing instant local exploration via CLI (`--demo`), Streamlit UI, and FastAPI.

## Cost, latency and observability

- Prompt caching on the stable prefix (tools, system prompt, history), which every loop iteration resends.
- Configurable reasoning effort (default `medium`) and bounded step budget.
- Every run records per-span timing, token usage (including cache reads), and USD cost to JSONL
  (with corrupted-line resilience on read) and optionally emits OpenTelemetry spans (`RP_OTEL_ENABLED=true`).

## Evaluation methodology

- **Retrieval** is scored at document level (hit@k, recall@k, MRR, nDCG@k) across BM25, dense, hybrid,
  and reranked modes, with CI regression gates (`--min-hit`, `--min-recall`, `--min-mrr`).
- **Answers** are graded by an LLM judge against expert references with a three-level rubric and
  optional concurrent workers (`--workers`). A keyword check runs alongside as a cheap sanity signal.
- **Categories** separate failure modes: a regression in `temporal` (conflicting sources) is a
  different bug from one in `numerical`.

## Known limitations

- The judge uses the same model family as the agent. A different judge model, or human spot checks, would reduce self-preference bias.
- Document-level retrieval metrics don't penalize retrieving the right document but the wrong section.
- Uploaded files and multi-turn API sessions are stored in local temp storage / memory; distributed deployments would back them with object storage, Redis, and a persistent vector store.
