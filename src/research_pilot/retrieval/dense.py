"""Dense (embedding) retrieval with an on-disk embedding cache."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from ..ingestion.models import Chunk
from .base import SearchResult

logger = logging.getLogger(__name__)


class EmbedderUnavailable(RuntimeError):
    """The embedding backend cannot be loaded (missing package or model download failed)."""


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via ``fastembed``; no API key or GPU required."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None):
        self.model_name = model_name
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise EmbedderUnavailable("Install the 'dense' extra: pip install 'research-pilot[dense]'") from e
        try:
            self._model = TextEmbedding(model_name, cache_dir=str(cache_dir) if cache_dir else None)
        except Exception as e:
            raise EmbedderUnavailable(f"Could not load embedding model {model_name!r}: {e}") from e

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return np.asarray(m / np.clip(norms, 1e-12, None), dtype=np.float32)


class DenseRetriever:
    """Cosine-similarity search over chunk embeddings.

    Embeddings are cached in ``cache_dir`` under a key derived from the embedding
    model and every chunk's content, so re-indexing an unchanged corpus is free and
    any edit to a document invalidates the cache automatically.
    """

    name = "dense"

    def __init__(self, chunks: list[Chunk], embedder: Embedder, cache_dir: Path | None = None):
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks")
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = _normalize(self._load_or_embed(cache_dir))

    def _cache_key(self) -> str:
        h = hashlib.sha256(self.embedder.model_name.encode())
        for c in self.chunks:
            h.update(c.fingerprint.encode())
        return h.hexdigest()[:24]

    def _load_or_embed(self, cache_dir: Path | None) -> np.ndarray:
        path = cache_dir / "embeddings" / f"{self._cache_key()}.npy" if cache_dir else None
        if path and path.exists():
            try:
                cached = np.asarray(np.load(path), dtype=np.float32)
                if cached.ndim == 2 and cached.shape[0] == len(self.chunks):
                    logger.info("Loaded cached embeddings from %s", path)
                    return cached
                logger.warning("Ignoring embedding cache %s with unexpected shape %s", path, cached.shape)
            except (OSError, ValueError) as e:
                logger.warning("Ignoring corrupted embedding cache %s: %s", path, e)
        vectors = self.embedder.embed_documents([c.text_for_embedding() for c in self.chunks])
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
        return vectors

    def search(self, query: str, k: int = 5, doc_filter: str | None = None) -> list[SearchResult]:
        if k <= 0:
            return []
        q = _normalize(self.embedder.embed_query(query)[None, :])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        out: list[SearchResult] = []
        for idx in order:
            chunk = self.chunks[int(idx)]
            if doc_filter and chunk.doc_id != doc_filter:
                continue
            out.append(SearchResult(chunk, float(scores[idx]), {self.name: len(out) + 1}))
            if len(out) == k:
                break
        return out
