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

The loop in `agent/core.py` is about 150 lines and makes these behaviors explicit:

| Situation | Handling |
|---|---|
| Parallel tool calls | All results go back in one `user` message, matched by `tool_use_id` |
| Invalid tool input | Validated with JSON Schema; returned as `is_error` so the model corrects itself |
| Unparseable streamed tool JSON | The turn is re-issued, at most twice |
| Step budget reached | The final call sets `tool_choice: none`, forcing an answer from the evidence so far |
| `max_tokens` during a tool call | The truncated call is never executed |
| Refusal | Conversation rolled back; the request uses server-side model fallback first |
| API error | Conversation rolled back so the session stays valid |

Assistant turns are stored exactly as returned, including thinking blocks, which the API
requires when the history is replayed for follow-up questions.

## Retrieval

**BM25 from scratch.** The tokenizer keeps version strings like `4.2.1` and IDs like
`B-2207` intact, because in technical corpora exact identifiers carry most of the signal.
Titles and section headings are indexed with the chunk text.

**Dense retrieval.** Local ONNX embeddings (fastembed, `bge-small-en-v1.5`), so no extra API
or GPU is needed. Embeddings are cached under a hash of the model name and every chunk's
content: unchanged corpora load instantly, and any edit invalidates the cache.

**Fusion.** Reciprocal Rank Fusion (`k = 60`) combines rankings without calibrating scores
across retrievers. Each fused result records its per-retriever ranks, which the Retrieval Lab
shows.

**Chunking.** Chunks never cross a heading or page boundary, so every chunk has a precise
citation label (`Document > Section` or `p. N`). Within a section, paragraphs are packed to
about 160 words with a 30-word overlap.

## Grounding

The model must cite `[chunk_id]`. After each run the cited IDs are compared with the IDs the
model actually received from tools. Unseen IDs are reported as `invalid_citations` and
tracked as a metric. This catches fabricated citations cheaply, without a second model call.

## Cost and latency controls

- Prompt caching on the stable prefix (tools, system prompt, history), which every loop iteration resends.
- Configurable reasoning effort (default `medium`).
- A step budget bounds the worst case.
- Traces record cache reads separately, so cache effectiveness is visible.

## Evaluation methodology

- **Retrieval** is scored at document level (did the right documents surface?) because chunk boundaries change with chunking settings, while the source documents don't.
- **Answers** are graded by an LLM judge against expert references with a three-level rubric. A keyword check runs alongside as a cheap sanity signal (`--no-judge` uses it alone).
- **Categories** separate failure modes: a regression in `temporal` (conflicting sources) is a different bug from one in `numerical`.

## Known limitations

- The judge uses the same model family as the agent. A different judge model, or human spot checks, would reduce self-preference bias.
- Document-level retrieval metrics don't penalize retrieving the right document but the wrong section.
- Uploaded files are indexed in memory per session; a persistent vector store would be needed at larger scale.
