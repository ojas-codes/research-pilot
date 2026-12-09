"""Okapi BM25 lexical retrieval, implemented without external search libraries."""

from __future__ import annotations

import math
import re
from collections import Counter

from ..ingestion.models import Chunk
from .base import SearchResult

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "does",
        "do",
        "did",
        "can",
        "i",
        "we",
        "you",
        "our",
        "your",
    ]
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens, keeping version numbers ("4.2.1") and IDs ("B-2207") intact, minus stopwords."""
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss") and tok.isalpha():
            tok = tok[:-1]
        out.append(tok)
    return out


class BM25Retriever:
    """score(q,d) = Σ_t IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Cannot build an index over zero chunks")
        self.chunks = chunks
        self.k1, self.b = k1, b
        # Index the title and section too, so "warranty" matches a chunk under a "Warranty" heading.
        self._tfs = [Counter(tokenize(c.text_for_embedding())) for c in chunks]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avgdl = (sum(self._lens) / len(self._lens)) or 1.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5, doc_filter: str | None = None) -> list[SearchResult]:
        if k <= 0:
            return []
        terms = tokenize(query)
        if not terms:
            return []
        scored = []
        for chunk, tf, dl in zip(self.chunks, self._tfs, self._lens, strict=True):
            if doc_filter and chunk.doc_id != doc_filter:
                continue
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            if s > 0:
                scored.append((s, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [SearchResult(c, s, {self.name: i}) for i, (s, c) in enumerate(scored[:k], start=1)]
