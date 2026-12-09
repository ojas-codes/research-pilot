"""FastAPI application exposing ResearchPilot as a REST + SSE streaming service.

Run locally:
    rp serve --port 8000
    # or: uvicorn research_pilot.api.app:app --reload
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import anthropic
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .. import __version__
from ..agent import (
    AgentResult,
    Completed,
    Conversation,
    DemoResearchAgent,
    ResearchAgent,
    TextDelta,
    ToolCall,
    ToolResult,
    TraceStore,
)
from ..config import Settings, get_settings
from ..ingestion.models import Chunk
from ..retrieval import KnowledgeBase, build_knowledge_base
from .schemas import (
    AskRequest,
    AskResponse,
    ChunkResponse,
    DocumentInfo,
    HealthResponse,
    SearchHitResponse,
    SearchRequest,
    SearchResponse,
    ToolStepResponse,
    TraceListResponse,
    UsageResponse,
)

logger = logging.getLogger(__name__)


class SessionStore:
    """Thread-safe, bounded LRU store for multi-turn ``Conversation`` histories."""

    def __init__(self, max_sessions: int = 128):
        self._max = max(1, max_sessions)
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, Conversation] = OrderedDict()

    def get_or_create(self, session_id: str) -> Conversation:
        with self._lock:
            conv = self._sessions.get(session_id)
            if conv is not None:
                self._sessions.move_to_end(session_id)
                return conv
            conv = Conversation()
            self._sessions[session_id] = conv
            while len(self._sessions) > self._max:
                self._sessions.popitem(last=False)
            return conv

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


def _api_key_present() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def _chunk_to_schema(c: Chunk) -> ChunkResponse:
    return ChunkResponse(
        chunk_id=c.chunk_id,
        doc_id=c.doc_id,
        title=c.title,
        section=c.section,
        page=c.page,
        citation_label=c.citation_label,
        text=c.text,
    )


def _result_to_schema(r: AgentResult, session_id: str | None, demo_mode: bool) -> AskResponse:
    return AskResponse(
        question=r.question,
        answer=r.answer,
        status=r.status,
        session_id=session_id,
        trace_id=r.trace_id,
        citations=r.citations,
        invalid_citations=r.invalid_citations,
        retrieved_chunk_ids=r.retrieved_chunk_ids,
        steps=[
            ToolStepResponse(
                name=s.name,
                input=s.input,
                output=s.output,
                is_error=s.is_error,
                duration_ms=round(s.duration_ms, 2),
            )
            for s in r.steps
        ],
        usage=UsageResponse(
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            cache_read_tokens=r.usage.cache_read_tokens,
            cache_write_tokens=r.usage.cache_write_tokens,
            total_tokens=r.usage.total_tokens,
        ),
        model_calls=r.model_calls,
        latency_s=round(r.latency_s, 4),
        cost_usd=r.cost_usd,
        demo_mode=demo_mode,
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def create_app(
    settings: Settings | None = None,
    kb: KnowledgeBase | None = None,
    client: Any | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for tests and production."""
    cfg = settings or get_settings()
    state: dict[str, Any] = {
        "settings": cfg,
        "kb": kb,
        "client": client,
        "trace_store": TraceStore(cfg.trace_dir),
        "sessions": SessionStore(max_sessions=cfg.max_sessions),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if state["kb"] is None:
            logger.info("Building knowledge base from %s (mode=%s)", cfg.docs_dir, cfg.retrieval_mode)
            state["kb"] = build_knowledge_base(cfg)
        yield

    app = FastAPI(
        title="ResearchPilot API",
        version=__version__,
        description=(
            "Agentic RAG service over private documents with hybrid retrieval, "
            "verified citations, SSE streaming, and trace observability."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info(
            "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    def _get_kb() -> KnowledgeBase:
        active_kb: KnowledgeBase | None = state["kb"]
        if active_kb is None:
            active_kb = build_knowledge_base(cfg)
            state["kb"] = active_kb
        return active_kb

    def _resolve_agent(demo_override: bool | None) -> tuple[ResearchAgent | DemoResearchAgent, bool]:
        has_live = state["client"] is not None or _api_key_present()
        if demo_override is True:
            use_demo = True
        elif demo_override is False:
            if not has_live:
                raise HTTPException(
                    status_code=503,
                    detail="Live Claude mode requested, but ANTHROPIC_API_KEY is not configured.",
                )
            use_demo = False
        else:
            use_demo = cfg.demo_mode or not has_live

        active_kb = _get_kb()
        trace_store: TraceStore = state["trace_store"]
        if use_demo:
            return DemoResearchAgent(active_kb, cfg, trace_store=trace_store), True
        return ResearchAgent(active_kb, cfg, client=state["client"], trace_store=trace_store), False

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        active_kb = _get_kb()
        has_live = state["client"] is not None or _api_key_present()
        mode: str = "demo" if (cfg.demo_mode or not has_live) else "live"
        return HealthResponse(
            status="ok",
            version=__version__,
            mode="demo" if mode == "demo" else "live",
            documents=len(active_kb.documents),
            chunks=len(active_kb.chunks),
            retrieval_modes=active_kb.available_modes,
            default_retrieval_mode=active_kb.default_mode,
        )

    @app.get("/ready", response_model=HealthResponse, tags=["system"])
    def ready() -> HealthResponse:
        return health()

    @app.get("/v1/documents", response_model=list[DocumentInfo], tags=["knowledge-base"])
    def list_documents() -> list[DocumentInfo]:
        active_kb = _get_kb()
        stats = active_kb.document_stats()
        return [
            DocumentInfo(doc_id=d.doc_id, title=d.title, chunk_count=stats.get(d.doc_id, 0))
            for d in active_kb.documents
        ]

    @app.get("/v1/chunks", response_model=list[ChunkResponse], tags=["knowledge-base"])
    def get_chunk_by_query(
        chunk_id: str = Query(..., min_length=1, description="Chunk identifier, e.g. products/courier_c3.md#0"),
        include_neighbors: bool = Query(default=False, description="Include immediate neighbor chunks"),
    ) -> list[ChunkResponse]:
        active_kb = _get_kb()
        chunk = active_kb.get_chunk(chunk_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail=f"Unknown chunk_id: {chunk_id}")
        chunks = active_kb.neighbors(chunk_id, window=1) if include_neighbors else [chunk]
        return [_chunk_to_schema(c) for c in chunks]

    @app.get("/v1/chunks/{chunk_id:path}", response_model=list[ChunkResponse], tags=["knowledge-base"])
    def get_chunk(
        chunk_id: str,
        include_neighbors: bool = Query(default=False, description="Include immediate neighbor chunks"),
    ) -> list[ChunkResponse]:
        return get_chunk_by_query(chunk_id=chunk_id, include_neighbors=include_neighbors)

    @app.post("/v1/search", response_model=SearchResponse, tags=["retrieval"])
    def search(req: SearchRequest) -> SearchResponse:
        active_kb = _get_kb()
        if req.doc_filter and req.doc_filter not in active_kb.document_stats():
            raise HTTPException(status_code=404, detail=f"Unknown document: {req.doc_filter}")
        mode = req.mode or active_kb.default_mode
        if mode not in active_kb.available_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown retrieval mode {mode!r}. Available: {', '.join(active_kb.available_modes)}",
            )
        hits = active_kb.search(req.query, k=req.top_k, doc_filter=req.doc_filter, mode=mode)
        return SearchResponse(
            query=req.query,
            mode=mode,
            total=len(hits),
            hits=[
                SearchHitResponse(
                    rank=i,
                    score=round(h.score, 6),
                    ranks=h.ranks,
                    chunk=_chunk_to_schema(h.chunk),
                )
                for i, h in enumerate(hits, start=1)
            ],
        )

    @app.post("/v1/ask", response_model=AskResponse, tags=["agent"])
    def ask(req: AskRequest) -> AskResponse:
        agent, is_demo = _resolve_agent(req.demo)
        conv = state["sessions"].get_or_create(req.session_id) if req.session_id else None
        try:
            result = agent.ask(req.question, conversation=conv)
        except anthropic.AuthenticationError as exc:
            raise HTTPException(status_code=401, detail="Claude API authentication failed.") from exc
        except anthropic.APIError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream Claude API error: {exc}") from exc
        return _result_to_schema(result, req.session_id, is_demo)

    @app.post("/v1/ask/stream", tags=["agent"])
    def ask_stream(req: AskRequest) -> StreamingResponse:
        agent, is_demo = _resolve_agent(req.demo)
        conv = state["sessions"].get_or_create(req.session_id) if req.session_id else None

        def event_generator() -> Iterator[str]:
            try:
                for ev in agent.run(req.question, conversation=conv):
                    if isinstance(ev, ToolCall):
                        yield _sse(
                            "tool_call",
                            {"tool_use_id": ev.tool_use_id, "name": ev.name, "input": ev.input, "step": ev.step},
                        )
                    elif isinstance(ev, ToolResult):
                        yield _sse(
                            "tool_result",
                            {
                                "tool_use_id": ev.tool_use_id,
                                "name": ev.name,
                                "is_error": ev.is_error,
                                "duration_ms": round(ev.duration_ms, 2),
                                "chunk_ids": list(ev.chunk_ids),
                            },
                        )
                    elif isinstance(ev, TextDelta):
                        yield _sse("text_delta", {"text": ev.text, "step": ev.step})
                    elif isinstance(ev, Completed):
                        payload = _result_to_schema(ev.result, req.session_id, is_demo).model_dump()
                        yield _sse("completed", payload)
            except anthropic.APIError as exc:
                yield _sse("error", {"detail": f"Claude API error: {exc}"})

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.delete("/v1/sessions/{session_id}", status_code=204, tags=["agent"])
    def delete_session(session_id: str) -> Response:
        state["sessions"].delete(session_id)
        return Response(status_code=204)

    @app.get("/v1/traces", response_model=TraceListResponse, tags=["observability"])
    def list_traces(limit: int = Query(default=50, ge=1, le=500)) -> TraceListResponse:
        rows = state["trace_store"].load(limit=limit)
        return TraceListResponse(total=len(rows), traces=rows)

    @app.get("/v1/traces/{trace_id}", tags=["observability"])
    def get_trace(trace_id: str) -> dict[str, Any]:
        store: TraceStore = state["trace_store"]
        row = store.get(trace_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")
        return row

    return app


app = create_app()
