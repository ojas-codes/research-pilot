"""The ResearchPilot agent: a streaming, multi-turn, tool-using loop on the Claude API.

``ResearchAgent.run`` yields typed events (text deltas, tool calls, tool results,
completion), so the CLI, the UI and the evaluator all drive the same loop and
only differ in how they render it.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import anthropic

from ..config import Settings
from ..retrieval import KnowledgeBase
from .prompts import SYSTEM_PROMPT
from .tools import ToolBox, ToolError, tool_schemas
from .tracing import Trace, TraceStore, Usage

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[([^\[\]\s]+#\d+)\]")
MAX_JSON_RETRIES = 2


# ---------------------------------------------------------------- events


@dataclass(frozen=True)
class TextDelta:
    text: str
    step: int


@dataclass(frozen=True)
class ToolCall:
    tool_use_id: str
    name: str
    input: dict[str, Any]
    step: int


@dataclass(frozen=True)
class ToolResult:
    tool_use_id: str
    name: str
    output: str
    is_error: bool
    duration_ms: float
    chunk_ids: tuple[str, ...]


@dataclass
class ToolStep:
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool
    duration_ms: float


@dataclass
class AgentResult:
    question: str
    answer: str
    status: str  # "completed" | "step_limit" | "refused" | "truncated" | "error"
    steps: list[ToolStep] = field(default_factory=list)
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model_calls: int = 0
    latency_s: float = 0.0
    cost_usd: float | None = None
    trace_id: str = ""


@dataclass(frozen=True)
class Completed:
    result: AgentResult


AgentEvent = TextDelta | ToolCall | ToolResult | Completed


# ---------------------------------------------------------------- conversation


@dataclass
class Conversation:
    """Message history across turns, so follow-up questions keep their context.

    Assistant turns are stored exactly as returned (including thinking blocks), as the
    API requires when the history is replayed.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)

    def checkpoint(self) -> int:
        return len(self.messages)

    def rollback(self, checkpoint: int) -> None:
        del self.messages[checkpoint:]


# ---------------------------------------------------------------- agent


class ResearchAgent:
    def __init__(
        self,
        kb: KnowledgeBase,
        settings: Settings,
        client: Any | None = None,
        trace_store: TraceStore | None = None,
    ):
        self.kb = kb
        self.settings = settings
        self.toolbox = ToolBox(kb, default_top_k=settings.top_k)
        self.client = client if client is not None else anthropic.Anthropic()
        self.trace_store = trace_store

    def _stream(self, messages: list[dict[str, Any]], final: bool) -> Any:
        params: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
            "system": SYSTEM_PROMPT,
            "tools": tool_schemas(streaming=True),
            "messages": messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.settings.effort},
            # Caches tools + system prompt + history, which every loop iteration resends.
            "cache_control": {"type": "ephemeral"},
            # On a safety-classifier refusal, the API retries on a fallback model.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if final:
            # Step budget exhausted: the model must answer with what it has.
            params["tool_choice"] = {"type": "none"}
        return self.client.beta.messages.stream(**params)

    def ask(self, question: str, conversation: Conversation | None = None) -> AgentResult:
        """Run to completion and return only the final result."""
        for event in self.run(question, conversation):
            if isinstance(event, Completed):
                return event.result
        raise RuntimeError("Agent loop ended without a result")  # pragma: no cover

    def run(self, question: str, conversation: Conversation | None = None) -> Iterator[AgentEvent]:
        conv = conversation if conversation is not None else Conversation()
        checkpoint = conv.checkpoint()
        conv.messages.append({"role": "user", "content": question})

        trace = Trace(question=question, model=self.settings.model)
        result = AgentResult(
            question=question,
            answer="Reached the step limit without a final answer.",
            status="step_limit",
            trace_id=trace.trace_id,
        )
        seen: dict[str, None] = {}
        json_retries = 0

        try:
            step = 0
            while step < self.settings.max_steps:
                step += 1
                final = step == self.settings.max_steps
                span = trace.start_span("llm", self.settings.model, step=step, forced_answer=final)
                try:
                    with self._stream(conv.messages, final) as stream:
                        for ev in stream:
                            if ev.type == "text":
                                yield TextDelta(ev.text, step)
                        response = stream.get_final_message()
                except ValueError:
                    # The SDK could not parse a streamed tool input at all; there is no
                    # tool_use_id to answer, so re-issue the turn (bounded).
                    trace.end_span(span, error="invalid_tool_json")
                    json_retries += 1
                    if json_retries > MAX_JSON_RETRIES:
                        raise
                    step -= 1
                    continue
                json_retries = 0
                result.model_calls += 1
                trace.usage.add(response.usage)
                trace.end_span(
                    span,
                    stop_reason=response.stop_reason,
                    served_by=getattr(response, "model", None),
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
                )

                if response.stop_reason == "refusal":
                    conv.rollback(checkpoint)
                    result.status = "refused"
                    result.answer = "The model declined to answer this request."
                    break

                tool_uses = [b for b in response.content if b.type == "tool_use"]
                text = "".join(b.text for b in response.content if b.type == "text").strip()

                if response.stop_reason == "max_tokens":
                    if not tool_uses:
                        conv.messages.append({"role": "assistant", "content": response.content})
                    result.status = "truncated"
                    result.answer = (text + "\n\n_[Truncated: the output token limit was reached.]_").strip()
                    break

                conv.messages.append({"role": "assistant", "content": response.content})

                if response.stop_reason == "pause_turn":
                    continue

                if not tool_uses:
                    # On the final step tools were disabled, so the answer was forced.
                    result.status = "step_limit" if final and step > 1 else "completed"
                    result.answer = text
                    break

                tool_results = []
                for block in tool_uses:
                    tool_input = block.input if isinstance(block.input, dict) else {}
                    yield ToolCall(block.id, block.name, tool_input, step)
                    tspan = trace.start_span("tool", block.name, input=tool_input)
                    t0 = time.perf_counter()
                    try:
                        out = self.toolbox.run(block.name, block.input)
                        content, is_error, ids = out.content, False, out.chunk_ids
                    except ToolError as e:
                        content, is_error, ids = f"Error: {e}", True, []
                    ms = (time.perf_counter() - t0) * 1000
                    trace.end_span(tspan, is_error=is_error, chunk_ids=ids)
                    for cid in ids:
                        seen.setdefault(cid, None)
                    result.steps.append(ToolStep(block.name, tool_input, content, is_error, ms))
                    yield ToolResult(block.id, block.name, content, is_error, ms, tuple(ids))
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": content,
                            "is_error": is_error,
                        }
                    )
                # All results in one user message keeps parallel tool use working.
                conv.messages.append({"role": "user", "content": tool_results})
        except anthropic.APIError as e:
            conv.rollback(checkpoint)
            result.status = "error"
            result.answer = f"Claude API error: {e}"
            logger.error("API error for trace %s: %s", trace.trace_id, e)
            trace.finish(result.answer, result.status)
            self._finalize(result, trace, seen)
            raise
        else:
            self._finalize(result, trace, seen)
        yield Completed(result)

    def _finalize(self, result: AgentResult, trace: Trace, seen: dict[str, None]) -> None:
        result.retrieved_chunk_ids = list(seen)
        cited = list(dict.fromkeys(CITATION_RE.findall(result.answer)))
        result.citations = [c for c in cited if c in seen]
        result.invalid_citations = [c for c in cited if c not in seen]
        if trace.status == "running":
            trace.finish(result.answer, result.status)
        result.usage = trace.usage
        result.latency_s = trace.latency_s
        result.cost_usd = trace.cost_usd
        if self.trace_store:
            try:
                self.trace_store.save(trace)
            except OSError:
                logger.exception("Could not save trace %s", trace.trace_id)
