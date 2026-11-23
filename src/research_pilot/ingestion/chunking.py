"""Structure-aware chunking.

Chunks never cross a section boundary, so every chunk has one heading (or page) it
can be cited by. Inside a section, paragraphs are packed greedily up to ``size``
words with ``overlap`` words carried between consecutive chunks.
"""

from __future__ import annotations

import re

from .models import Chunk, Document

_PARA_SPLIT = re.compile(r"\n\s*\n")


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")

    pieces: list[list[str]] = []
    for para in _PARA_SPLIT.split(text):
        words = para.split()
        pieces.extend(words[i : i + size] for i in range(0, len(words), size))

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(current) + len(piece) > size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
        current.extend(piece)
    if current:
        chunks.append(" ".join(current))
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
