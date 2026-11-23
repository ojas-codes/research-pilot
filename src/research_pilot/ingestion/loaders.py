"""Load Markdown, plain-text and PDF files into ``Document`` objects."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .models import Document, Section

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = frozenset({".md", ".markdown", ".txt", ".pdf"})
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def parse_markdown(doc_id: str, text: str) -> Document:
    """Split Markdown on headings, tracking the heading path (e.g. "Pricing > Support plans")."""
    title = Path(doc_id).stem.replace("_", " ").title()
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(heading=" > ".join(h for _, h in stack[1:]), text=body))
        buf.clear()

    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and not stack:
                title = heading
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(line)
    flush()
    return Document(doc_id=doc_id, title=title, sections=sections)


def parse_pdf(doc_id: str, path: Path) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    meta_title = (reader.metadata.title if reader.metadata else None) or ""
    sections = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(heading=f"Page {i}", text=text, page=i))
    title = meta_title.strip() or Path(doc_id).stem.replace("_", " ").title()
    return Document(doc_id=doc_id, title=title, sections=sections)


def load_document(path: Path, root: Path) -> Document:
    doc_id = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(doc_id, path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".md", ".markdown"}:
        return parse_markdown(doc_id, text)
    title = path.stem.replace("_", " ").title()
    return Document(doc_id=doc_id, title=title, sections=[Section(heading="", text=text)])


def load_directory(directory: str | Path) -> list[Document]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root}")
    docs = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            doc = load_document(path, root)
        except Exception:  # one bad file should not stop ingestion
            logger.exception("Failed to load %s", path)
            continue
        if doc.sections:
            docs.append(doc)
        else:
            logger.warning("Skipping %s: no extractable text", path)
    logger.info("Loaded %d documents from %s", len(docs), root)
    return docs
