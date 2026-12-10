"""Run retrieval and end-to-end agent evaluations and write reports."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..agent import ResearchAgent
from ..retrieval import KnowledgeBase
from .dataset import EvalCase
from .judge import LLMJudge
from .metrics import (
    contains_all,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    ranked_docs,
    recall_at_k,
    reciprocal_rank,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- retrieval


def evaluate_retrieval(
    kb: KnowledgeBase, cases: list[EvalCase], modes: list[str] | None = None, k: int = 5
) -> dict[str, Any]:
    """Document-level retrieval metrics and query latency (p50/p95 ms) for each retrieval mode."""
    modes = modes or kb.available_modes
    answerable = [c for c in cases if c.answerable]
    summary: dict[str, dict[str, float]] = {}
    per_case: dict[str, dict[str, Any]] = defaultdict(dict)
    empty_metrics = {
        f"hit@{k}": 0.0,
        f"recall@{k}": 0.0,
        "mrr": 0.0,
        f"ndcg@{k}": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
    }
    for mode in modes:
        if not answerable:
            summary[mode] = dict(empty_metrics)
            continue
        rows = []
        latencies_ms: list[float] = []
        for c in answerable:
            t0 = time.perf_counter()
            hits = kb.search(c.question, k=max(20, k), mode=mode)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            docs = ranked_docs([h.chunk.doc_id for h in hits])
            rel = set(c.expected_docs)
            row = {
                f"hit@{k}": hit_at_k(docs, rel, k),
                f"recall@{k}": recall_at_k(docs, rel, k),
                "mrr": reciprocal_rank(docs, rel),
                f"ndcg@{k}": ndcg_at_k(docs, rel, k),
            }
            rows.append(row)
            per_case[c.id][mode] = {"top_docs": docs[:k], "latency_ms": round(elapsed_ms, 2), **row}
        agg = {m: mean([r[m] for r in rows]) for m in rows[0]}
        agg["p50_ms"] = round(percentile(latencies_ms, 50), 2)
        agg["p95_ms"] = round(percentile(latencies_ms, 95), 2)
        summary[mode] = agg
    return {"k": k, "questions": len(answerable), "summary": summary, "per_case": dict(per_case)}


# ---------------------------------------------------------------- agent


@dataclass
class CaseResult:
    id: str
    category: str
    question: str
    answer: str
    status: str
    grade: str
    score: float
    judge_reasoning: str
    keyword_match: bool
    retrieval_recall: float
    citation_count: int
    invalid_citations: list[str]
    tool_calls: int
    latency_s: float
    total_tokens: int
    cost_usd: float | None
    tools_used: list[str] = field(default_factory=list)


def evaluate_agent(
    make_agent: Callable[[], ResearchAgent],
    cases: list[EvalCase],
    judge: LLMJudge | None,
    progress: Callable[[CaseResult], None] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    def _run_case(case: EvalCase) -> CaseResult:
        agent = make_agent()
        res = agent.ask(case.question)
        if judge is not None:
            verdict = judge.grade(case.question, case.reference_answer, res.answer)
            grade, score, reasoning = verdict.grade, verdict.score, verdict.reasoning
        else:
            ok = contains_all(res.answer, case.must_include) if case.answerable else False
            grade, score, reasoning = ("correct" if ok else "incorrect"), float(ok), "keyword match only"
        seen_docs = {cid.split("#")[0] for cid in res.retrieved_chunk_ids}
        return CaseResult(
            id=case.id,
            category=case.category,
            question=case.question,
            answer=res.answer,
            status=res.status,
            grade=grade,
            score=score,
            judge_reasoning=reasoning,
            keyword_match=contains_all(res.answer, case.must_include),
            retrieval_recall=recall_at_k(list(seen_docs), set(case.expected_docs), len(seen_docs) or 1),
            citation_count=len(res.citations),
            invalid_citations=res.invalid_citations,
            tool_calls=len(res.steps),
            latency_s=res.latency_s,
            total_tokens=res.usage.total_tokens,
            cost_usd=res.cost_usd,
            tools_used=[s.name for s in res.steps],
        )

    results: list[CaseResult] = []
    if workers > 1 and len(cases) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(cases))) as pool:
            for cr in pool.map(_run_case, cases):
                results.append(cr)
                if progress:
                    progress(cr)
    else:
        for case in cases:
            cr = _run_case(case)
            results.append(cr)
            if progress:
                progress(cr)
    return {"summary": summarize(results), "cases": [asdict(r) for r in results]}


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    def agg(rs: list[CaseResult]) -> dict[str, float]:
        answerable = [r for r in rs if r.category != "unanswerable"]
        costs = [r.cost_usd for r in rs if r.cost_usd is not None]
        return {
            "n": len(rs),
            "accuracy": mean([r.score for r in rs]),
            "strict_accuracy": mean([float(r.grade == "correct") for r in rs]),
            "retrieval_recall": mean([r.retrieval_recall for r in answerable]) if answerable else 1.0,
            "citation_rate": mean([float(r.citation_count > 0) for r in answerable]) if answerable else 1.0,
            "invalid_citation_rate": mean([float(bool(r.invalid_citations)) for r in rs]),
            "avg_tool_calls": mean([r.tool_calls for r in rs]),
            "latency_p50_s": percentile([r.latency_s for r in rs], 50),
            "latency_p95_s": percentile([r.latency_s for r in rs], 95),
            "avg_tokens": mean([r.total_tokens for r in rs]),
            "avg_cost_usd": mean(costs) if costs else 0.0,
            "total_cost_usd": sum(costs),
        }

    by_cat: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
    return {"overall": agg(results), "by_category": {c: agg(rs) for c, rs in sorted(by_cat.items())}}


# ---------------------------------------------------------------- reports


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v >= 100:
            return f"{v:,.1f}"
        if v >= 10:
            return f"{v:.1f}"
        return f"{v:.3f}"
    return str(v)


def write_report(name: str, payload: dict[str, Any], out_dir: Path, metadata: dict[str, Any]) -> Path:
    """Write ``<name>.json`` (machine-readable) and ``<name>.md`` (human-readable)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), **metadata}
    (out_dir / f"{name}.json").write_text(json.dumps({"metadata": meta, **payload}, indent=2, default=str))

    lines = [f"# Evaluation report: {name}", ""]
    lines += [f"- **{k}**: {v}" for k, v in meta.items()] + [""]
    summary = payload["summary"]
    if "overall" in summary:  # agent report
        rows = {"overall": summary["overall"], **summary["by_category"]}
        cols = list(summary["overall"])
        lines += ["| segment | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        lines += [f"| {seg} | " + " | ".join(_fmt(m[c]) for c in cols) + " |" for seg, m in rows.items()]
        lines += ["", "## Failures", ""]
        for c in payload["cases"]:
            if c["grade"] != "correct":
                lines += [
                    f"**{c['id']}** ({c['grade']}): {c['question']}",
                    f"> {c['answer'][:400]}",
                    "",
                    f"_Judge: {c['judge_reasoning']}_",
                    "",
                ]
    elif summary:  # retrieval report
        cols = list(next(iter(summary.values())))
        lines += ["| mode | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        lines += [f"| {mode} | " + " | ".join(_fmt(m[c]) for c in cols) + " |" for mode, m in summary.items()]
    path = out_dir / f"{name}.md"
    path.write_text("\n".join(lines) + "\n")
    return path
