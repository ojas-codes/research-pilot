from types import SimpleNamespace

import pytest
from tests.conftest import FakeClaude, response, text_block

from research_pilot.agent import ResearchAgent
from research_pilot.evaluation import (
    LLMJudge,
    Verdict,
    evaluate_agent,
    evaluate_retrieval,
    load_dataset,
    write_report,
)
from research_pilot.evaluation.metrics import (
    contains_all,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

DATASET = "eval/datasets/nimbus_qa.jsonl"


def test_dataset_is_valid_and_references_real_documents(kb):
    cases = load_dataset(DATASET)
    assert len(cases) == 120
    assert {c.category for c in cases} == {"factual", "multi_hop", "numerical", "temporal", "unanswerable"}
    known = set(kb.document_stats())
    for c in cases:
        assert set(c.expected_docs) <= known, c.id
        assert c.answerable == bool(c.expected_docs), c.id


def test_ranking_metrics():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, {"b", "z"}, 3) == 0.5
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert ndcg_at_k(ranked, {"a"}, 3) == 1.0
    assert 0 < ndcg_at_k(ranked, {"c"}, 3) < 1


def test_contains_all_is_formatting_insensitive():
    assert contains_all("Total: $311,520.", ["311520"])
    assert not contains_all("about 300k", ["311,520"])


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([], 95) == 0.0


def test_retrieval_eval_and_report(kb, tmp_path):
    result = evaluate_retrieval(kb, load_dataset(DATASET), k=5)
    assert set(result["summary"]) == {"bm25", "dense", "hybrid"}
    assert result["summary"]["bm25"]["hit@5"] >= 0.85
    assert "p50_ms" in result["summary"]["bm25"] and "p95_ms" in result["summary"]["bm25"]
    path = write_report("retrieval", result, tmp_path, {"dataset": DATASET})
    assert "| bm25 |" in path.read_text()


class FakeJudgeClient:
    def __init__(self, grade: str):
        verdict = Verdict(reasoning="r", grade=grade, abstained=False)
        parse = lambda **kw: SimpleNamespace(stop_reason="end_turn", parsed_output=verdict)  # noqa: E731
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=parse))


def test_agent_eval_with_judge(kb, settings, tmp_path):
    cases = load_dataset(DATASET)[:2]

    def make():
        return ResearchAgent(kb, settings, client=FakeClaude([response([text_block("12 hours.")], "end_turn")]))

    result = evaluate_agent(make, cases, LLMJudge("judge", client=FakeJudgeClient("partially_correct")))
    assert result["summary"]["overall"]["accuracy"] == 0.5
    assert result["summary"]["overall"]["n"] == 2
    md = write_report("agent", result, tmp_path, {"model": "test"}).read_text()
    assert "| overall |" in md and "## Failures" in md


def test_evaluate_retrieval_handles_empty_answerable(kb):
    unanswerable = [c for c in load_dataset(DATASET) if not c.answerable]
    res = evaluate_retrieval(kb, unanswerable, k=5)
    assert res["questions"] == 0
    assert res["summary"]["bm25"]["hit@5"] == 0.0


def test_evaluate_agent_concurrent_workers(kb, settings):
    cases = load_dataset(DATASET)[:3]

    def make():
        return ResearchAgent(kb, settings, client=FakeClaude([response([text_block("12 hours.")], "end_turn")]))

    result = evaluate_agent(make, cases, LLMJudge("j", client=FakeJudgeClient("correct")), workers=2)
    assert [c["id"] for c in result["cases"]] == [c.id for c in cases]
    assert result["summary"]["overall"]["accuracy"] == 1.0
