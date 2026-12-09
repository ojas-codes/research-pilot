"""Shared fixtures: a small corpus, a deterministic embedder and a scripted Claude client."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from research_pilot.config import Settings
from research_pilot.retrieval import build_knowledge_base

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests: no model download needed."""

    model_name = "test-hash-embedder"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(256, dtype=np.float32)
        for tok in text.lower().split():
            v[int(hashlib.md5(tok.strip(".,:;()").encode()).hexdigest(), 16) % 256] += 1
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    tmp = tmp_path_factory.mktemp("rp")
    return Settings(
        docs_dir=CORPUS,
        cache_dir=tmp / "cache",
        trace_dir=tmp / "traces",
        max_steps=4,
        max_retries=0,
        retry_base_delay_s=0.0,
    )


@pytest.fixture(scope="session")
def kb(settings: Settings):
    return build_knowledge_base(settings, mode="hybrid", embedder=HashEmbedder())


# ------------------------------------------------------------ fake Claude client


def text_block(text: str) -> Any:
    return SimpleNamespace(type="text", text=text)


def tool_block(id_: str, name: str, inp: dict) -> Any:
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


def response(content: list, stop_reason: str) -> Any:
    usage = SimpleNamespace(
        input_tokens=1000, output_tokens=100, cache_read_input_tokens=500, cache_creation_input_tokens=0
    )
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage, model="claude-opus-5-5")


class _Stream:
    def __init__(self, resp: Any):
        self.resp = resp

    def __enter__(self) -> _Stream:
        if isinstance(self.resp, Exception):
            raise self.resp
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __iter__(self):
        for b in self.resp.content:
            if b.type == "text":
                yield SimpleNamespace(type="text", text=b.text)

    def get_final_message(self) -> Any:
        return self.resp


class FakeClaude:
    """Replays scripted responses through the client.beta.messages.stream interface."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs: Any) -> _Stream:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return _Stream(self.responses.pop(0))
