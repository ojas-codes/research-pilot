"""Typed application settings, loaded from environment variables or a .env file.

Every field can be overridden with an ``RP_`` prefixed variable, e.g. ``RP_MODEL``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["bm25", "dense", "hybrid", "rerank"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RP_", env_file=".env", extra="ignore")

    # LLM
    model: str = "claude-opus-5-5"
    effort: Effort = "medium"
    max_steps: int = Field(default=8, ge=1, le=30, description="Maximum model calls per question")
    max_tokens: int = 32000
    judge_model: str = "claude-opus-5-5"
    max_retries: int = Field(default=3, ge=0, le=10, description="Retries on transient API errors")
    retry_base_delay_s: float = Field(default=0.5, ge=0.0, description="Initial backoff delay in seconds")
    request_timeout_s: float = Field(default=120.0, gt=0.0, description="HTTP timeout per API call")
    tool_workers: int = Field(default=4, ge=1, le=16, description="Thread pool size for parallel tool calls")
    demo_mode: bool = Field(default=False, description="Run offline extractive demo agent without an API key")

    # Observability
    otel_enabled: bool = Field(default=False, description="Emit OpenTelemetry spans for agent and tool calls")

    # Data and storage
    docs_dir: Path = Path("data/corpus")
    cache_dir: Path = Path(".cache")
    trace_dir: Path = Path(".traces")

    # Ingestion
    chunk_size: int = Field(default=160, ge=20, description="Target chunk size in words")
    chunk_overlap: int = Field(default=30, ge=0)

    # Retrieval
    retrieval_mode: RetrievalMode = "hybrid"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal rank fusion constant")
    rerank_enabled: bool = Field(default=False, description="Register second-stage reranker mode")
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=15, ge=2, le=50)

    # API server
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_sessions: int = Field(default=128, ge=1, le=10000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
