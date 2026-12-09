"""Build a searchable knowledge base from a directory of documents."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..config import RetrievalMode, Settings
from ..ingestion import Chunk, Document, chunk_documents, load_directory
from .base import Retriever, SearchResult
from .bm25 import BM25Retriever
from .dense import DenseRetriever, Embedder, EmbedderUnavailable, FastEmbedEmbedder
from .hybrid import HybridRetriever
from .rerank import (
    FastEmbedReranker,
    LexicalCrossReranker,
    Reranker,
    RerankerUnavailable,
    RerankingRetriever,
)

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeBase:
    documents: list[Document]
    chunks: list[Chunk]
    retrievers: dict[str, Retriever]
    default_mode: str
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_id: dict[str, Chunk] = {}
        self._by_doc: dict[str, list[Chunk]] = defaultdict(list)
        self._pos_in_doc: dict[str, int] = {}
        for chunk in self.chunks:
            self._by_id[chunk.chunk_id] = chunk
            doc_list = self._by_doc[chunk.doc_id]
            self._pos_in_doc[chunk.chunk_id] = len(doc_list)
            doc_list.append(chunk)
        self._doc_stats: dict[str, int] = {doc_id: len(cs) for doc_id, cs in self._by_doc.items()}

    def search(
        self, query: str, k: int = 5, doc_filter: str | None = None, mode: str | None = None
    ) -> list[SearchResult]:
        chosen = mode or self.default_mode
        if chosen not in self.retrievers:
            available = ", ".join(self.retrievers)
            raise ValueError(f"Unknown retrieval mode {chosen!r}. Available: {available}")
        return self.retrievers[chosen].search(query, k=k, doc_filter=doc_filter)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def neighbors(self, chunk_id: str, window: int = 1) -> list[Chunk]:
        """The chunk plus its neighbors in the same document, in reading order."""
        chunk = self._by_id.get(chunk_id)
        if chunk is None:
            return []
        doc_chunks = self._by_doc[chunk.doc_id]
        i = self._pos_in_doc[chunk_id]
        return doc_chunks[max(0, i - window) : i + window + 1]

    def document_stats(self) -> dict[str, int]:
        return dict(self._doc_stats)

    @property
    def available_modes(self) -> list[str]:
        return list(self.retrievers)


def build_knowledge_base(
    settings: Settings,
    docs_dir: Path | None = None,
    mode: RetrievalMode | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> KnowledgeBase:
    docs = load_directory(docs_dir or settings.docs_dir)
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise ValueError("No text could be extracted from the corpus")

    mode = mode or settings.retrieval_mode
    warnings: list[str] = []
    retrievers: dict[str, Retriever] = {"bm25": BM25Retriever(chunks)}

    if mode in ("dense", "hybrid", "rerank"):
        try:
            emb = embedder or FastEmbedEmbedder(settings.embedding_model, settings.cache_dir / "models")
            dense = DenseRetriever(chunks, emb, settings.cache_dir)
            retrievers["dense"] = dense
            retrievers["hybrid"] = HybridRetriever([retrievers["bm25"], dense], rrf_k=settings.rrf_k)
        except EmbedderUnavailable as e:
            warnings.append(f"Dense retrieval unavailable, falling back to BM25 only. {e}")
            logger.warning(warnings[-1])
            if mode in ("dense", "hybrid"):
                mode = "bm25"

    if mode == "rerank" or settings.rerank_enabled or reranker is not None:
        base = retrievers.get("hybrid", retrievers["bm25"])
        active_reranker: Reranker
        if reranker is not None:
            active_reranker = reranker
        else:
            try:
                active_reranker = FastEmbedReranker(settings.rerank_model, settings.cache_dir / "models")
            except RerankerUnavailable as e:
                warnings.append(f"ONNX cross-encoder unavailable, using lexical cross-reranker. {e}")
                logger.info(warnings[-1])
                active_reranker = LexicalCrossReranker()
        retrievers["rerank"] = RerankingRetriever(base, active_reranker, candidates=settings.rerank_candidates)

    return KnowledgeBase(docs, chunks, retrievers, default_mode=mode, warnings=warnings)
