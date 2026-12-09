"""Pydantic v2 request and response schemas for the ResearchPilot HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    mode: Literal["live", "demo"]
    documents: int
    chunks: int
    retrieval_modes: list[str]
    default_retrieval_mode: str


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    chunk_count: int


class ChunkResponse(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None = None
    citation_label: str
    text: str


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"query": "battery recall lot B-2207", "top_k": 5, "mode": "hybrid"},
            ]
        }
    )

    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str | None = Field(default=None, description="Retrieval mode: bm25 | dense | hybrid | rerank")
    doc_filter: str | None = Field(default=None, description="Optional doc_id filter")


class SearchHitResponse(BaseModel):
    rank: int
    score: float
    ranks: dict[str, int]
    chunk: ChunkResponse


class SearchResponse(BaseModel):
    query: str
    mode: str
    total: int
    hits: list[SearchHitResponse]


class AskRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"question": "What caused the Lakeside General outage?", "session_id": "demo-session"},
            ]
        }
    )

    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=128, description="Optional multi-turn session id")
    demo: bool | None = Field(
        default=None,
        description="Force offline demo mode (true) or live Claude API (false); defaults to auto-detect.",
    )


class ToolStepResponse(BaseModel):
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool
    duration_ms: float


class UsageResponse(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    total_tokens: int


class AskResponse(BaseModel):
    question: str
    answer: str
    status: str
    session_id: str | None = None
    trace_id: str
    citations: list[str]
    invalid_citations: list[str]
    retrieved_chunk_ids: list[str]
    steps: list[ToolStepResponse]
    usage: UsageResponse
    model_calls: int
    latency_s: float
    cost_usd: float | None = None
    demo_mode: bool = False


class TraceListResponse(BaseModel):
    total: int
    traces: list[dict[str, Any]]
