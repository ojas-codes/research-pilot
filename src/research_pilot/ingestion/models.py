"""Core data types for ingested content."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Section:
    """A contiguous span of a document under one heading (or one PDF page)."""

    heading: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Document:
    doc_id: str  # path relative to the corpus root, e.g. "policies/security.md"
    title: str
    sections: list[Section] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


@dataclass(frozen=True)
class Chunk:
    """The unit of retrieval. ``chunk_id`` is stable: "<doc_id>#<index>"."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    page: int | None = None

    @property
    def citation_label(self) -> str:
        loc = f"p. {self.page}" if self.page else self.section
        return f"{self.title} > {loc}" if loc else self.title

    def text_for_embedding(self) -> str:
        # Prefixing the title and section gives each chunk context it lacks on its own.
        return f"{self.title}. {self.section}. {self.text}"

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text_for_embedding().encode()).hexdigest()[:16]
