"""Second-stage reranking for retrieval candidates.

Provides a ``Reranker`` protocol with two concrete implementations:
- ``FastEmbedReranker``: local ONNX cross-encoder via ``fastembed`` (optional extra).
- ``LexicalCrossReranker``: zero-dependency deterministic reranker combining exact term
  coverage, bigram proximity, title/heading overlap, and prior rank fusion.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Protocol

from .base import Retriever, SearchResult
from .bm25 import tokenize

logger = logging.getLogger(__name__)


class RerankerUnavailable(RuntimeError):
    """Raised when the requested cross-encoder reranker cannot be loaded."""


class Reranker(Protocol):
    model_name: str

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]: ...


class FastEmbedReranker:
    """Local ONNX cross-encoder reranker powered by ``fastembed``."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir: Path | None = None):
        self.model_name = model_name
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as e:
            raise RerankerUnavailable("Install the 'dense' extra: pip install 'research-pilot[dense]'") from e
        try:
            self._model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None)
        except Exception as e:
            raise RerankerUnavailable(f"Could not load reranker model {model_name!r}: {e}") from e

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not results or top_k <= 0:
            return []
        passages = [r.chunk.text_for_embedding() for r in results]
        scores = [float(s) for s in self._model.rerank(query, passages)]
        ranked = sorted(zip(results, scores, strict=True), key=lambda x: x[1], reverse=True)[:top_k]
        return [SearchResult(r.chunk, score, {**r.ranks, "rerank": i}) for i, (r, score) in enumerate(ranked, start=1)]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return set(itertools.pairwise(tokens))


class LexicalCrossReranker:
    """Fast, deterministic cross-feature reranker with zero external model dependencies.

    Scores each candidate using query-term coverage, ordered bigram phrase overlap,
    title/heading match, and reciprocal-rank prior from the first-stage retriever.
    """

    model_name = "lexical-cross-v1"

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not results or top_k <= 0:
            return []
        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = _bigrams(q_tokens)

        scored: list[tuple[float, SearchResult]] = []
        for idx, r in enumerate(results, start=1):
            doc_tokens = tokenize(r.chunk.text_for_embedding())
            doc_set = set(doc_tokens)
            heading_tokens = set(tokenize(f"{r.chunk.title} {r.chunk.section}"))

            coverage = len(q_set & doc_set) / len(q_set) if q_set else 0.0
            heading_hit = len(q_set & heading_tokens) / len(q_set) if q_set else 0.0
            if q_bigrams:
                doc_bigrams = _bigrams(doc_tokens)
                phrase_overlap = len(q_bigrams & doc_bigrams) / len(q_bigrams)
            else:
                phrase_overlap = 0.0

            # Preserve strong first-stage ranking signal via reciprocal-rank prior.
            prior = 1.0 / (10.0 + idx)
            score = 0.45 * coverage + 0.20 * phrase_overlap + 0.15 * heading_hit + 2.0 * prior
            scored.append((score, r))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            SearchResult(r.chunk, score, {**r.ranks, "rerank": i})
            for i, (score, r) in enumerate(scored[:top_k], start=1)
        ]


class RerankingRetriever:
    """Two-stage retriever: fetch ``candidates`` from ``base`` then rerank to ``k``."""

    name = "rerank"

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 15):
        self.base = base
        self.reranker = reranker
        self.candidates = candidates

    def search(self, query: str, k: int = 5, doc_filter: str | None = None) -> list[SearchResult]:
        if k <= 0:
            return []
        pool = self.base.search(query, k=max(self.candidates, k), doc_filter=doc_filter)
        if not pool:
            return []
        return self.reranker.rerank(query, pool, top_k=k)
