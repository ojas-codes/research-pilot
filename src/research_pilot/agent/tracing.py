"""Lightweight run tracing: spans, token usage, cost, JSONL persistence and optional OpenTelemetry export."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# USD per million tokens. Cache-write prices are estimates (1.25x input); verify against
# https://platform.claude.com/docs/en/about-claude/pricing before relying on cost figures.
PRICING: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}


def otel_span(name: str, enabled: bool = False, **attributes: Any) -> AbstractContextManager[Any]:
    """Start an OpenTelemetry span when ``enabled`` is True and ``opentelemetry-api`` is installed."""
    if not enabled:
        return nullcontext()
    try:
        from opentelemetry import trace as otel_trace
    except ImportError:  # pragma: no cover
        return nullcontext()
    tracer = otel_trace.get_tracer("research_pilot")
    safe_attrs = {k: (v if isinstance(v, (bool, str, int, float)) else str(v)) for k, v in attributes.items()}
    return tracer.start_as_current_span(name, attributes=safe_attrs)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, usage: Any) -> None:
        self.input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(usage, "output_tokens", 0) or 0
        self.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.cache_write_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def cost_usd(self, model: str) -> float | None:
        p = PRICING.get(model)
        if p is None:
            return None
        return (
            self.input_tokens * p["input"]
            + self.output_tokens * p["output"]
            + self.cache_read_tokens * p["cache_read"]
            + self.cache_write_tokens * p["cache_write"]
        ) / 1_000_000


@dataclass
class Span:
    kind: str  # "llm" | "tool"
    name: str
    start: float
    end: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return (self.end - self.start) * 1000


@dataclass
class Trace:
    question: str
    model: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    spans: list[Span] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    answer: str = ""
    status: str = "running"
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    latency_s: float = 0.0

    def start_span(self, kind: str, name: str, **attrs: Any) -> Span:
        span = Span(kind, name, time.perf_counter() - self._t0, attributes=attrs)
        self.spans.append(span)
        return span

    def end_span(self, span: Span, **attrs: Any) -> None:
        span.end = time.perf_counter() - self._t0
        span.attributes.update(attrs)

    def finish(self, answer: str, status: str) -> None:
        self.answer, self.status = answer, status
        self.latency_s = time.perf_counter() - self._t0

    @property
    def cost_usd(self) -> float | None:
        return self.usage.cost_usd(self.model)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_t0", None)
        d["cost_usd"] = self.cost_usd
        d["usage"]["total_tokens"] = self.usage.total_tokens
        return d


class TraceStore:
    """Appends finished traces to ``<dir>/traces-YYYY-MM-DD.jsonl``."""

    def __init__(self, directory: Path):
        self.directory = directory

    def save(self, trace: Trace) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"traces-{trace.started_at[:10]}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict(), default=str) + "\n")

    def load(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.directory.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        for path in sorted(self.directory.glob("traces-*.jsonl"), reverse=True):
            for line_no, line in enumerate(reversed(path.read_text(encoding="utf-8").splitlines()), start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed trace line %d in %s", line_no, path)
                    continue
                if len(rows) >= limit:
                    return rows
        return rows

    def get(self, trace_id: str) -> dict[str, Any] | None:
        """Look up a single trace by id across stored JSONL files."""
        if not self.directory.is_dir():
            return None
        for path in sorted(self.directory.glob("traces-*.jsonl"), reverse=True):
            for line in reversed(path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                try:
                    row: dict[str, Any] = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("trace_id") == trace_id:
                    return row
        return None
