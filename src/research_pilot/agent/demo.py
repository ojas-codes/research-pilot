"""Offline extractive demo agent for zero-API-key evaluation and interactive demos.

Implements the exact same streaming ``AgentEvent`` contract as ``ResearchAgent`` using
local retrieval (``ToolBox``) and sentence-level extractive grounding, so the CLI, Web UI,
and FastAPI service can be explored end-to-end without an ``ANTHROPIC_API_KEY``.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from typing import Any

from ..config import Settings
from ..retrieval import KnowledgeBase, tokenize
from .core import (
    CITATION_RE,
    AgentEvent,
    AgentResult,
    Completed,
    Conversation,
    TextDelta,
    ToolCall,
    ToolResult,
    ToolStep,
)
from .tools import ToolBox, ToolError
from .tracing import Trace, TraceStore

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_ARITH_RE = re.compile(r"(?<![A-Za-z0-9_])(\d[\d,]*(?:\.\d+)?(?:\s*[+\-*/]\s*\d[\d,]*(?:\.\d+)?)+)(?![A-Za-z0-9_])")


def _pick_best_sentences(question: str, text: str, limit: int = 2) -> list[str]:
    q_terms = set(tokenize(question))
    raw_lines = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    # Skip Markdown table separator rows like |---|---|
    candidates = [s for s in raw_lines if not re.fullmatch(r"\|[-:\s|]+\|", s)]
    if not candidates:
        return [text[:240].strip()]
    scored = []
    for idx, sent in enumerate(candidates):
        s_terms = set(tokenize(sent))
        overlap = len(q_terms & s_terms)
        scored.append((overlap, -idx, sent))
    scored.sort(reverse=True)
    chosen = [sent for overlap, _, sent in scored[:limit] if overlap > 0]
    return chosen or candidates[:1]


class DemoResearchAgent:
    """Deterministic local agent that exercises the real retrieval + tool + tracing pipeline."""

    def __init__(
        self,
        kb: KnowledgeBase,
        settings: Settings,
        trace_store: TraceStore | None = None,
    ):
        self.kb = kb
        self.settings = settings
        self.toolbox = ToolBox(kb, default_top_k=settings.top_k)
        self.trace_store = trace_store

    def ask(self, question: str, conversation: Conversation | None = None) -> AgentResult:
        for event in self.run(question, conversation):
            if isinstance(event, Completed):
                return event.result
        raise RuntimeError("Demo agent loop ended without a result")  # pragma: no cover

    def run(self, question: str, conversation: Conversation | None = None) -> Iterator[AgentEvent]:
        conv = conversation if conversation is not None else Conversation()
        conv.messages.append({"role": "user", "content": question})

        trace = Trace(question=question, model="demo-extractive")
        result = AgentResult(
            question=question,
            answer="",
            status="completed",
            trace_id=trace.trace_id,
        )
        seen: dict[str, None] = {}

        # Step 1: Search the knowledge base through ToolBox.
        search_input: dict[str, Any] = {"query": question, "top_k": min(self.settings.top_k, 5)}
        yield ToolCall("demo_search_1", "search_knowledge_base", search_input, step=1)
        tspan = trace.start_span("tool", "search_knowledge_base", input=search_input)
        t0 = time.perf_counter()
        try:
            out = self.toolbox.run("search_knowledge_base", search_input)
            content, is_error, ids = out.content, False, out.chunk_ids
        except ToolError as e:
            content, is_error, ids = f"Error: {e}", True, []
        ms = (time.perf_counter() - t0) * 1000
        trace.end_span(tspan, is_error=is_error, chunk_ids=ids)
        for cid in ids:
            seen.setdefault(cid, None)
        result.steps.append(ToolStep("search_knowledge_base", search_input, content, is_error, ms))
        yield ToolResult("demo_search_1", "search_knowledge_base", content, is_error, ms, tuple(ids))

        # Step 2 (optional): Evaluate an explicit arithmetic expression if present in the question.
        calc_note = ""
        arith_match = _ARITH_RE.search(question)
        if arith_match:
            expr = arith_match.group(1)
            calc_input = {"expression": expr}
            yield ToolCall("demo_calc_1", "calculator", calc_input, step=1)
            cspan = trace.start_span("tool", "calculator", input=calc_input)
            t1 = time.perf_counter()
            try:
                cout = self.toolbox.run("calculator", calc_input)
                ccontent, cis_err = cout.content, False
                calc_note = f"\n\n**Calculation:** `{expr}` = **{ccontent}**"
            except ToolError as e:
                ccontent, cis_err = f"Error: {e}", True
            cms = (time.perf_counter() - t1) * 1000
            trace.end_span(cspan, is_error=cis_err, chunk_ids=[])
            result.steps.append(ToolStep("calculator", calc_input, ccontent, cis_err, cms))
            yield ToolResult("demo_calc_1", "calculator", ccontent, cis_err, cms, ())

        # Step 3: Build grounded extractive response from the retrieved chunks.
        if not ids:
            answer = (
                "I could not find relevant passages in the knowledge base to answer that question. "
                "Try rephrasing with more specific terms, or add an `ANTHROPIC_API_KEY` for full Claude synthesis."
            )
            if calc_note:
                answer = calc_note.strip()
        else:
            bullets: list[str] = []
            for cid in ids[:3]:
                chunk = self.kb.get_chunk(cid)
                if chunk is None:
                    continue
                picked = " ".join(_pick_best_sentences(question, chunk.text, limit=2))
                bullets.append(f"- {picked} [{cid}]")
            lead = (
                f"_[Offline Demo Mode — extractive summary from top {len(bullets)} retrieved passages; "
                "set `ANTHROPIC_API_KEY` for full Claude reasoning.]_\n\n"
            )
            answer = lead + "\n".join(bullets) + calc_note

        # Stream answer in small chunks so CLI/UI/SSE render smoothly.
        words = answer.split(" ")
        for i in range(0, len(words), 6):
            piece = (" " if i > 0 else "") + " ".join(words[i : i + 6])
            yield TextDelta(piece, step=2)

        conv.messages.append({"role": "assistant", "content": answer})
        result.answer = answer
        result.retrieved_chunk_ids = list(seen)
        cited = list(dict.fromkeys(CITATION_RE.findall(result.answer)))
        result.citations = [c for c in cited if c in seen]
        result.invalid_citations = [c for c in cited if c not in seen]
        trace.finish(result.answer, result.status)
        result.usage = trace.usage
        result.latency_s = trace.latency_s
        result.cost_usd = 0.0
        if self.trace_store:
            try:
                self.trace_store.save(trace)
            except OSError:
                logger.exception("Could not save demo trace %s", trace.trace_id)

        yield Completed(result)
