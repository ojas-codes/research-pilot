"""Hybrid retrieval with Reciprocal Rank Fusion (Cormack et al., 2009).

RRF combines ranked lists without needing comparable scores:
    score(d) = Σ_r 1 / (k + rank_r(d))
BM25 is strong on exact identifiers (product codes, version numbers); dense
retrieval is strong on paraphrases. Fusing them is robust to either one missing.
"""

from __future__ import annotations

from collections.abc import Sequence

from .base import Retriever, SearchResult


def reciprocal_rank_fusion(
    result_lists: dict[str, list[SearchResult]], k: int = 60, limit: int = 5
) -> list[SearchResult]:
    fused: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    chunks = {}
    for name, results in result_lists.items():
        for rank, r in enumerate(results, start=1):
            cid = r.chunk.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(cid, {})[name] = rank
            chunks[cid] = r.chunk
    order = sorted(fused, key=lambda c: fused[c], reverse=True)[:limit]
    return [SearchResult(chunks[c], fused[c], ranks[c]) for c in order]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, candidates: int = 20):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.candidates = candidates

    def search(self, query: str, k: int = 5, doc_filter: str | None = None) -> list[SearchResult]:
        lists = {r.name: r.search(query, k=self.candidates, doc_filter=doc_filter) for r in self.retrievers}
        return reciprocal_rank_fusion(lists, k=self.rrf_k, limit=k)
