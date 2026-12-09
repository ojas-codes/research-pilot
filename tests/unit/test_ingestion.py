import pytest
from tests.conftest import CORPUS

from research_pilot.ingestion import chunk_document, load_directory, parse_markdown, split_words


def test_parse_markdown_tracks_heading_path():
    doc = parse_markdown("x.md", "# Title\n\nIntro text.\n\n## A\n\nAlpha.\n\n### A1\n\nNested.\n\n## B\n\nBeta.")
    assert doc.title == "Title"
    assert [s.heading for s in doc.sections] == ["", "A", "A > A1", "B"]


def test_split_words_respects_size_and_overlap():
    text = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(40)) for p in range(5))
    chunks = split_words(text, size=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 110 for c in chunks)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_split_words_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        split_words("text", size, overlap)


def test_chunks_never_cross_sections_and_ids_are_stable():
    doc = parse_markdown("d.md", "# T\n\n## S1\n\none two\n\n## S2\n\nthree four")
    chunks = chunk_document(doc, size=50, overlap=5)
    assert [(c.chunk_id, c.section, c.text) for c in chunks] == [
        ("d.md#0", "S1", "one two"),
        ("d.md#1", "S2", "three four"),
    ]


def test_load_directory_reads_markdown_and_pdf():
    docs = {d.doc_id: d for d in load_directory(CORPUS)}
    assert len(docs) == 12
    pdf = docs["incidents/IR-2025-11_battery_recall.pdf"]
    assert pdf.title.startswith("Incident Report IR-2025-11")
    assert "B-2207" in pdf.text
    assert pdf.sections[0].page == 1


def test_load_directory_missing_dir():
    with pytest.raises(FileNotFoundError):
        load_directory("does/not/exist")


def test_markdown_table_preserves_row_structure():
    table = "| Product | Price |\n|---|---|\n| Courier C3 | 29,500 |\n| Sweep S1 | 41,000 |"
    chunks = split_words(table, size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].splitlines()[0] == "| Product | Price |"
    assert chunks[0].splitlines()[2] == "| Courier C3 | 29,500 |"


def test_oversized_table_repeats_header_on_splits():
    rows = "\n".join(f"| Item {i} | Description word{i} value |" for i in range(12))
    table = f"| Name | Details |\n|---|---|\n{rows}"
    chunks = split_words(table, size=25, overlap=0)
    assert len(chunks) > 1
    for c in chunks:
        assert c.splitlines()[0] == "| Name | Details |"


def test_fenced_code_block_kept_intact():
    text = 'Intro line.\n\n```json\n{\n  "status": "ok"\n}\n```\n\nOutro line.'
    chunks = split_words(text, size=80, overlap=5)
    assert len(chunks) == 1
    assert '```json\n{\n  "status": "ok"\n}\n```' in chunks[0]
