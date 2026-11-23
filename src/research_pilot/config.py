"""Typed application settings, loaded from environment variables or a .env file.

Every field can be overridden with an ``RP_`` prefixed variable, e.g. ``RP_MODEL``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["bm25", "dense", "hybrid"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RP_", env_file=".env", extra="ignore")

    # LLM
    model: str = "claude-opus-5-5"
    effort: Effort = "medium"
    max_steps: int = Field(default=8, ge=1, le=30, description="Maximum model calls per question")
    max_tokens: int = 32000
    judge_model: str = "claude-opus-5-5"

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
