# Building ResearchPilot: Why I Built an Agentic RAG System From Scratch, What Broke, and What a 120-Question Ablation Taught Me

Most RAG tutorials end at *"embed PDFs, stuff top-5 chunks into a prompt, call LangChain, ship a demo."*
That looks fine on three hand-picked queries—and quietly breaks on real technical documents the moment a user asks a multi-hop question, cites a part number like `B-2207`, or hits a pricing table that changed between 2025 and 2026.

This write-up documents the engineering decisions behind **ResearchPilot** (`github.com/ojas-codes/research-pilot`), the concrete bugs I caught while hardening it, and the measured accuracy, latency, and cost trade-offs from a **120-question, 24-document evaluation suite**.

---

## 1. Why a Hand-Written Agent Loop Instead of an Orchestration Framework

Single-shot RAG retrieves once with the user's raw wording and hopes all required facts land in the first `k` chunks. On enterprise questions, that fails in three predictable ways:

1. **Multi-hop dependencies:** *"What was the dollar value of Lakeside General's July 2025 SLA credit?"* requires three separate documents—the incident report (99.1% uptime, 11 robots), the SLA (10% credit tier below 99.5%), and the 2025 price list ($390/month)—and you don't know which price tier to look up until you read the incident report.
2. **Exact arithmetic:** Discount tiers, multi-year RaaS buyouts, and SLA penalties should never rely on LLM mental math.
3. **Vocabulary mismatch:** If the first query misses, an agent can inspect what came back and rephrase.

Writing the streaming loop directly on the Claude Messages API (`src/research_pilot/agent/core.py`) took ~200 lines of typed Python and gave me explicit control over failure modes that frameworks tend to hide behind layers of abstraction:

- **Concurrent parallel tool execution:** Independent `tool_use` blocks in a turn execute concurrently via `ThreadPoolExecutor` while returning results in deterministic order inside a single `user` message.
- **Transient retry vs. fast failure:** HTTP 429/5xx and connection errors retry with exponential backoff (`RP_MAX_RETRIES`), while 4xx authentication/schema errors fail fast and roll back conversation state cleanly.
- **Bounded worst case:** When `max_steps` is reached, the final call sets `tool_choice: {"type": "none"}` so the user gets a grounded answer from gathered evidence instead of a crash.
- **Post-hoc citation verification:** Every `[chunk_id]` in the final response is checked against the exact set of chunk IDs returned by tools during that run. Fabricated citations are flagged deterministically at zero extra LLM cost.

---

## 2. Four Real Bugs I Found and Fixed

Auditing the codebase like a production reviewer surfaced bugs that looked harmless until tested on real technical corpora:

### Bug 1: A BM25 tokenizer that contradicted the design doc
Our design notes claimed technical IDs like `B-2207` and `IR-2025-11` stayed intact. In reality, `_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")` split every hyphenated token into separate pieces (`["b", "2207"]`), hurting exact-identifier lookup on incident codes and protocol names like `NIM-2.1`. Updating the regex to `r"[a-z0-9]+(?:[.-][a-z0-9]+)*"` fixed the mismatch while preserving version numbers like `4.2.1`.

### Bug 2: Naive word chunking destroyed Markdown pricing tables
Splitting paragraphs on `\n\s*\n` and joining tokens with `" "` turned structured Markdown tables (`| Product | List price |`) into unreadable single-line soup. Rewriting `split_words()` in `ingestion/chunking.py` to detect Markdown tables and fenced code blocks kept line structure intact—and when a table exceeds `chunk_size`, it splits cleanly on row boundaries while repeating the header row on every split chunk.

### Bug 3: Thousands-comma stripping broke multi-argument calculator calls
The sandboxed AST calculator stripped commas with `expression.replace(",", "")` so `"1,000 / 4"` worked. The moment I added safe math helpers (`round(10 / 3, 2)`, `min(10, 4, 8)`), `replace(",", "")` turned `max(10, 4, 8)` into `max(10 4 8)`—a syntax error caught immediately by unit tests! Replacing it with a targeted thousands-separator regex `r"(?<=\d),(?=\d{3}\b)"` preserved both `"1,000 / 4"` and `"min(1,000, 500)"`, alongside expression-length, AST-node, exponent, and magnitude DoS guards.

### Bug 4: Shared temp folders & URL fragment stripping in the UI/API
In Streamlit, uploaded files defaulted to `rp_uploads_x` because `st.session_state["sid"]` was never initialized—meaning concurrent sessions could overwrite each other's uploads. Meanwhile, exposing `/v1/chunks/{chunk_id}` in FastAPI failed on IDs like `pricing.md#2` because HTTP clients strip `#2` as a URL fragment! Isolating uploads by per-session UUID + SHA-256 content hashes and adding `GET /v1/chunks?chunk_id=...` solved both cleanly.

---

## 3. The 120-Question Retrieval & Latency Ablation

A tiny 25–30 question benchmark over 12 files is too easy to game—even plain BM25 hits `1.000` there. To get a believable signal, I expanded the Nimbus Robotics corpus to **24 interconnected enterprise documents** (overlapping product lines like Courier C3 vs. C3 Pro, 2024–2026 policy revisions, RaaS leasing, HIPAA/GDPR addenda, API changelogs, and 4 incident postmortems) and built a **120-question evaluation suite** across 5 categories (`42 factual` including natural-language paraphrases, `26 multi-hop`, `24 numerical`, `16 temporal conflict`, and `12 unanswerable`).

Measured across all **108 answerable queries** (`k = 5`, local CPU ONNX models via `fastembed`):

| Retrieval Mode | hit@5 | recall@5 | MRR | nDCG@5 | p50 latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| **BM25** (custom tokenizer) | 0.991 | 0.978 | 0.913 | 0.913 | **0.3 ms** | **0.7 ms** |
| **Dense** (`BAAI/bge-small-en-v1.5`) | 0.991 | 0.974 | 0.878 | 0.889 | 14.9 ms | 21.4 ms |
| **Hybrid (RRF, k = 60)** | **1.000** | **0.986** | 0.930 | **0.928** | 16.7 ms | 32.9 ms |
| **Hybrid + Cross-Encoder Rerank** (`ms-marco-MiniLM-L-6-v2`) | 0.991 | 0.969 | **0.940** | 0.927 | 624.7 ms | 1,073.5 ms |

### What the numbers actually taught me

1. **Hybrid RRF beats BOTH single retrievers on every quality metric for ~17 ms p50:**
   BM25 excels on exact codes (`B-2207`, `802.11r`, `UL 2743`), while Dense catches paraphrases where exact words never appear (*"Do hallway cameras save footage to the cloud?"* → *"raw video frames are never recorded or uploaded"*). Fusing them with Reciprocal Rank Fusion lifted `recall@5` to **0.986**, `MRR` to **0.930**, and `nDCG@5` to **0.928**—while keeping `p95` under **33 ms**.
2. **Cross-encoder reranking is NOT a free win:**
   Reranking 15 fused candidates on CPU pushed top-1 ranking (**MRR**) to a peak of **0.940**, proving the cross-encoder really does sharpen the #1 passage. **However**, it added **~37× latency** (`624.7 ms p50` / `1,073.5 ms p95`) and slightly *lowered* multi-hop `recall@5` (`0.986 → 0.969`) because pairwise relevance scoring crowds multiple chunks from the single strongest document into the top 5, occasionally pushing out the second document needed for a 2-hop answer.
3. **Architectural takeaway:** Keeping **Hybrid RRF** as the default delivers the best recall-per-millisecond for an agent that synthesizes multi-document answers, while keeping **Rerank** available as an opt-in mode when top-1 precision justifies an extra ~600 ms CPU budget.

---

## 4. Speed, Cost, and Zero-Key Usability

Latency and unit economics matter as much as accuracy in production systems:

- **Offline Demo Mode (measured across all 120 questions, Hybrid retrieval + AST calculator + citation validation):** **`13.2 ms p50`**, **`19.8 ms p95`**, **`$0.00 / query`**. Shipping an offline extractive mode using the exact same `ToolBox` and event stream also means recruiters and users can test the live deployed app immediately without bringing an Anthropic API key.
- **Prompt caching impact on live Claude queries:** An agentic loop resends tool schemas, the system prompt, and conversation history on every step. Marking the stable prefix with `cache_control: {"type": "ephemeral"}` cuts per-query LLM cost by **53–56%** on a typical 2-step RAG turn (~6.2k input + 320 output tokens):

| Model | Uncached / query | Cached / query | Savings | Approx. INR / query |
|---|---:|---:|---:|---:|
| `claude-haiku-5-5` | $0.00078 | **$0.00037** | 53% | ~₹0.03 |
| `claude-sonnet-5-5` | $0.01560 | **$0.00686** | 56% | ~₹0.58 |
| `claude-opus-5-5` | $0.03120 | **$0.01372** | 56% | ~₹1.15 |

---

## 5. Testing, Guardrails, and Continuous Regression Gates

AI systems regress silently whenever someone tweaks chunk overlap, swaps an embedding model, or edits a prompt. To prevent silent regressions:

- **82 offline pytest tests (91% coverage)** exercise the agent loop, FastAPI REST/SSE endpoints, CLI, chunker, BM25/dense/reranker, and evaluator in ~12 seconds with zero external API calls.
- **CI retrieval regression gates** (`rp eval retrieval --rerank --min-hit 0.95 --min-recall 0.90 --min-mrr 0.85`) fail pull requests automatically if retrieval quality drops.
- **Defense-in-depth security:** Untrusted retrieved passages are wrapped in XML-escaped `<passage>` tags with an explicit prompt-injection boundary, the AST calculator blocks expression DoS, and Bandit (`ruff S`) security checks run on every commit alongside strict `mypy` typing and Docker image verification.

---

*Code, benchmarks, and deployment configs:* [github.com/ojas-codes/research-pilot](https://github.com/ojas-codes/research-pilot)
