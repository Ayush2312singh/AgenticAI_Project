"""Shared test setup: a fake embedder, so tests never download or run the real model."""

import hashlib
import math
import re

import pytest

from backend.retrieval import embeddings
from backend.retrieval.keyword_search import split_identifier

# Words the fake embedder treats as the same thing, to imitate "understanding meaning".
SYNONYMS = {"authenticate": "login", "authentication": "login", "signin": "login", "credentials": "login",
            "purchase": "order", "buy": "order", "checkout": "order"}
DIMENSIONS = 64


class FakeEmbedder:
    model_name = "fake-test-model"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[A-Za-z0-9]+", text):
            for part in {word.lower(), *split_identifier(word)}:
                part = SYNONYMS.get(part, part)
                vector[int(hashlib.md5(part.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    embedder = FakeEmbedder()
    monkeypatch.setattr(embeddings, "get_embedder", lambda: embedder)
    return embedder
