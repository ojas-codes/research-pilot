# Changelog

All notable changes to ResearchPilot are documented in this file.

## [0.3.0] - 2026-12-10

### Added
- **FastAPI REST & SSE streaming service** (`research_pilot.api`, `rp serve`) with `/health`,
  `/ready`, `/v1/documents`, `/v1/chunks/{id}`, `/v1/search`, `/v1/ask`, `/v1/ask/stream` (SSE),
  `/v1/sessions/{id}`, `/v1/traces`, request-ID middleware, and bounded thread-safe LRU session storage.
- **Second-stage reranking** (`research_pilot.retrieval.rerank`): `Reranker` protocol with
  `FastEmbedReranker` (ONNX cross-encoder) and zero-dependency `LexicalCrossReranker` fallback.
- **Offline Demo Mode** (`DemoResearchAgent`, `rp ask --demo`, Streamlit sidebar toggle, API auto-demo)
  so users can explore end-to-end tool calls, verified citations, and traces without an API key.
- **OpenTelemetry tracing** (`RP_OTEL_ENABLED=true`) for agent loop, LLM steps, and tool executions.
- **CI retrieval regression gates** (`--min-hit`, `--min-recall`, `--min-mrr`), concurrent agent
  evaluation (`--workers`), Docker Compose stack (`docker-compose.yml`), and CLI/API test suites.

### Fixed
- **BM25 tokenizer**: Preserved hyphenated identifiers (`B-2207`, `IR-2025-11`, `NIM-2.1`) to match
  the documented design.
- **Structure-aware chunking**: Preserved Markdown tables (repeating headers on split) and fenced
  code blocks instead of flattening them onto one line.
- **True parallel tool execution**: Independent `tool_use` blocks now execute concurrently via
  `ThreadPoolExecutor` while preserving result ordering.
- **API resilience**: Added exponential-backoff retries on transient 429/5xx/connection errors and
  configurable HTTP request timeouts.
- **Security hardening**: Added prompt-injection boundary in system prompt, XML attribute escaping
  for passages, and length/AST/magnitude DoS guards in `safe_eval`.
- **Streamlit UI**: Fixed per-session upload directory isolation, content-hashed upload cache keys,
  and `"max"` reasoning effort slider crash.
- **Indexing & tracing**: Pre-indexed document chunks for `O(1)` neighbor lookup, validated dense
  embedding cache integrity, and skipped corrupted JSONL lines in `TraceStore.load`.

## [0.2.0] - 2026-11-13

- Initial release with hybrid BM25 + dense RRF retrieval, streaming Claude agent loop, Streamlit UI,
  Typer CLI, and 30-question evaluation suite.
