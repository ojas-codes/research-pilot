"""Retrieval and answer metrics."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence


def ranked_docs(chunk_doc_ids: Sequence[str]) -> list[str]:
    """Collapse a ranked chunk list to a ranked, de-duplicated document list."""
    return list(dict.fromkeys(chunk_doc_ids))


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & relevant)) if relevant else 1.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    if not relevant:
        return 1.0
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def _norm(text: str) -> str:
    return re.sub(r"[\s$,]", "", text.lower())


def contains_all(answer: str, required: Sequence[str]) -> bool:
    """Lenient keyword check: case-, whitespace-, comma- and dollar-sign-insensitive."""
    a = _norm(answer)
    return all(_norm(r) in a for r in required)


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
