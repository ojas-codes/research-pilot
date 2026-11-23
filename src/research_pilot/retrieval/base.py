"""Shared retrieval types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..ingestion.models import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float
    # Per-retriever ranks (1-based) that contributed to a fused result, for explainability.
    ranks: dict[str, int] = field(default_factory=dict)


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5, doc_filter: str | None = None) -> list[SearchResult]: ...
