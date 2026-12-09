"""Structure-aware chunking.

Chunks never cross a section boundary, so every chunk has one heading (or page) it
can be cited by. Markdown tables and fenced code blocks keep their line structure
instead of being flattened onto one line; prose paragraphs are packed greedily up to
``size`` words with ``overlap`` words carried between consecutive chunks.
"""

from __future__ import annotations

import re

from .models import Chunk, Document

_PARA_SPLIT = re.compile(r"\n\s*\n")


def _is_table_block(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and all(ln.startswith("|") for ln in lines)


def _is_code_block(block: str) -> bool:
    stripped = block.strip()
    return stripped.startswith("```") and stripped.endswith("```")


def _split_structured_blocks(text: str) -> list[tuple[str, bool]]:
    """Split text into blocks, preserving fenced code blocks intact."""
    blocks: list[tuple[str, bool]] = []
    lines = text.splitlines()
    buf: list[str] = []
    in_fence = False

    def flush_prose() -> None:
        raw = "\n".join(buf).strip()
        buf.clear()
        if not raw:
            return
        for para in _PARA_SPLIT.split(raw):
            p = para.strip()
            if not p:
                continue
            blocks.append((p, _is_table_block(p)))

    for line in lines:
        if line.strip().startswith("```"):
            if in_fence:
                buf.append(line)
                blocks.append(("\n".join(buf).strip(), True))
                buf.clear()
                in_fence = False
            else:
                flush_prose()
                in_fence = True
                buf.append(line)
        else:
            buf.append(line)

    if in_fence:
        blocks.append(("\n".join(buf).strip(), True))
    else:
        flush_prose()
    return blocks


def _split_oversized_table(table: str, size: int) -> list[str]:
    """Split a large Markdown table on row boundaries while repeating the header."""
    lines = [ln for ln in table.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table]
    header = lines[:2]
    header_words = sum(len(ln.split()) for ln in header)
    rows = lines[2:]
    out: list[str] = []
    current = list(header)
    cur_words = header_words
    for row in rows:
        rw = len(row.split())
        if len(current) > 2 and cur_words + rw > size:
            out.append("\n".join(current))
            current = list(header)
            cur_words = header_words
        current.append(row)
        cur_words += rw
    if len(current) > 2:
        out.append("\n".join(current))
    return out or [table]


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")

    pieces: list[tuple[str, int, bool]] = []
    for block, structured in _split_structured_blocks(text):
        words = block.split()
        if not words:
            continue
        if structured:
            if _is_table_block(block) and len(words) > size:
                for sub in _split_oversized_table(block, size):
                    pieces.append((sub, len(sub.split()), True))
            else:
                pieces.append((block, len(words), True))
        elif len(words) > size:
            for i in range(0, len(words), size):
                sl = words[i : i + size]
                pieces.append((" ".join(sl), len(sl), False))
        else:
            pieces.append((" ".join(words), len(words), False))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for piece_text, piece_words, _structured in pieces:
        if current_parts and current_words + piece_words > size:
            joined = "\n\n".join(current_parts)
            chunks.append(joined)
            if overlap:
                tail = joined.split()[-overlap:]
                current_parts = [" ".join(tail)]
                current_words = len(tail)
            else:
                current_parts = []
                current_words = 0
        current_parts.append(piece_text)
        current_words += piece_words

    if current_parts:
        chunks.append("\n\n".join(current_parts))
    return chunks


def chunk_document(doc: Document, size: int = 160, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        for text in split_words(section.text, size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section.heading,
                    text=text,
                    page=section.page,
                )
            )
    return chunks


def chunk_documents(docs: list[Document], size: int = 160, overlap: int = 30) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, size, overlap)]
