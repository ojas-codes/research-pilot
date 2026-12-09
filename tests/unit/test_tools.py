import json

import pytest

from research_pilot.agent import ToolBox, ToolError, safe_eval


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("2 + 3 * 4", 14),
        ("12 * 29500 * (1 - 0.12)", 311520),
        ("-2 ** 3", -8),
        ("7 % 3", 1),
        ("1,000 / 4", 250),
    ],
)
def test_safe_eval(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "x + 1", "1 / 0", "2 ** 1000", "1 +", "'a' * 3"])
def test_safe_eval_rejects(expr):
    with pytest.raises(ToolError):
        safe_eval(expr)


def test_search_returns_passages_with_chunk_ids(kb):
    out = ToolBox(kb).run("search_knowledge_base", {"query": "Pro plan price 2026", "top_k": 3})
    assert len(out.chunk_ids) == 3
    assert all(f'chunk_id="{cid}"' in out.content for cid in out.chunk_ids)


def test_schema_validation_rejects_bad_input(kb):
    box = ToolBox(kb)
    with pytest.raises(ToolError, match="Invalid input"):
        box.run("search_knowledge_base", {"query": "x", "top_k": 99})
    with pytest.raises(ToolError, match="Invalid input"):
        box.run("calculator", {"expression": "1+1", "extra": True})
    with pytest.raises(ToolError, match="Unknown tool"):
        box.run("delete_everything", {})


def test_unknown_document_and_chunk(kb):
    box = ToolBox(kb)
    with pytest.raises(ToolError, match="Unknown document"):
        box.run("search_knowledge_base", {"query": "x", "document": "nope.md"})
    with pytest.raises(ToolError, match="Unknown chunk_id"):
        box.run("read_chunk", {"chunk_id": "nope.md#0"})


def test_read_chunk_with_neighbors_and_list_documents(kb):
    box = ToolBox(kb)
    cid = kb.chunks[1].chunk_id
    assert cid in box.run("read_chunk", {"chunk_id": cid, "include_neighbors": True}).chunk_ids
    docs = json.loads(box.run("list_documents", {}).content)
    assert len(docs) == 12 and {"doc_id", "title"} <= docs[0].keys()


def test_calculator_formats_output(kb):
    assert ToolBox(kb).run("calculator", {"expression": "8 * 420 * 12"}).content == "40,320"


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("round(10 / 3, 2)", 3.33),
        ("abs(-42.5)", 42.5),
        ("min(10, 4, 8)", 4),
        ("max(10, 4, 8)", 10),
    ],
)
def test_safe_eval_math_helpers(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr",
    [
        "1 + " * 100 + "1",
        "999999999 ** 10",
        "round(1, 2, 3)",
        "abs(1, 2)",
    ],
)
def test_safe_eval_dos_and_arg_guards(expr):
    with pytest.raises(ToolError):
        safe_eval(expr)


def test_render_escapes_xml_attributes():
    rendered = ToolBox._render('doc"1.md#0', 'Title "Quoted" <Tag>', "Body text")
    assert 'chunk_id="doc&quot;1.md#0"' in rendered
    assert 'source="Title &quot;Quoted&quot; &lt;Tag&gt;"' in rendered
