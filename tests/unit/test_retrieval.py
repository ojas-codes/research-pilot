import pytest

from research_pilot.ingestion import Chunk
from research_pilot.retrieval import BM25Retriever, SearchResult, reciprocal_rank_fusion, tokenize


def _chunk(i: int, text: str = "x") -> Chunk:
    return Chunk(f"d.md#{i}", "d.md", "D", "", text)


def test_tokenize_keeps_version_numbers_and_drops_stopwords():
    assert tokenize("What changed in firmware 4.2.1 for the Robots?") == [
        "changed",
        "firmware",
        "4.2.1",
        "robot",
    ]


def test_bm25_prefers_exact_identifier(kb):
    top = kb.search("lot B-2207 battery swelling", k=1, mode="bm25")[0]
    assert top.chunk.doc_id == "incidents/IR-2025-11_battery_recall.pdf"


def test_doc_filter_restricts_results(kb):
    hits = kb.search("price", k=10, mode="hybrid", doc_filter="commercial/price_update_2026.md")
    assert hits and {h.chunk.doc_id for h in hits} == {"commercial/price_update_2026.md"}


def test_rrf_rewards_agreement_between_retrievers():
    a, b, c = _chunk(0), _chunk(1), _chunk(2)
    fused = reciprocal_rank_fusion(
        {
            "bm25": [SearchResult(a, 9, {}), SearchResult(b, 8, {})],
            "dense": [SearchResult(b, 0.9, {}), SearchResult(c, 0.8, {})],
        },
        k=60,
        limit=3,
    )
    assert fused[0].chunk is b  # ranked by both
    assert fused[0].ranks == {"bm25": 2, "dense": 1}
    assert {r.chunk.chunk_id for r in fused} == {"d.md#0", "d.md#1", "d.md#2"}


def test_hybrid_and_dense_modes_available_with_embedder(kb):
    assert set(kb.available_modes) == {"bm25", "dense", "hybrid"}
    assert kb.default_mode == "hybrid"
    hit = kb.search("elevator handshake outage Lakeside", k=1)[0]
    assert hit.chunk.doc_id == "incidents/IR-2025-07_lakeside.md"
    assert hit.ranks  # fused results explain which retrievers ranked them


def test_dense_embeddings_are_cached(settings, kb):
    files = list((settings.cache_dir / "embeddings").glob("*.npy"))
    assert len(files) == 1


def test_fallback_to_bm25_when_embedder_unavailable(settings, monkeypatch):
    from research_pilot.retrieval import EmbedderUnavailable, build_knowledge_base, index

    def boom(*a, **k):
        raise EmbedderUnavailable("no model")

    monkeypatch.setattr(index, "FastEmbedEmbedder", boom)
    kb = build_knowledge_base(settings, mode="hybrid")
    assert kb.available_modes == ["bm25"] and kb.default_mode == "bm25"
    assert kb.warnings


def test_neighbors(kb):
    first = kb.chunks[0]
    ids = [c.chunk_id for c in kb.neighbors(first.chunk_id)]
    assert ids[0] == first.chunk_id and len(ids) <= 2


def test_bm25_rejects_empty():
    with pytest.raises(ValueError):
        BM25Retriever([])
