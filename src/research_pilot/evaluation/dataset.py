"""Evaluation dataset schema and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["factual", "multi_hop", "numerical", "temporal", "unanswerable"]


class EvalCase(BaseModel):
    id: str
    category: Category
    question: str
    reference_answer: str
    expected_docs: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.category != "unanswerable"


def load_dataset(path: str | Path) -> list[EvalCase]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cases = [EvalCase.model_validate_json(line) for line in lines if line.strip()]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case ids in dataset")
    return cases
