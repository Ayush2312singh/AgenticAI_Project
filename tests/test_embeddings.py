import sys
import types

import numpy as np
import pytest

from backend.retrieval import embeddings
from backend.retrieval.embeddings import QUERY_PREFIX, SentenceTransformerEmbedder, chunk_to_text


class StubModel:
    """Stands in for sentence_transformers.SentenceTransformer, and records how it is called."""

    created = []
    calls = []

    def __init__(self, name):
        StubModel.created.append(name)

    def encode(self, texts, **options):
        StubModel.calls.append((texts, options))
        return np.ones((len(texts), 3)) if isinstance(texts, list) else np.ones(3)


@pytest.fixture
def stub(monkeypatch):
    StubModel.created, StubModel.calls = [], []
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = StubModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)


def test_model_is_loaded_lazily_and_only_once(stub):
    embedder = SentenceTransformerEmbedder()
    assert StubModel.created == []
    embedder.embed_documents(["a"])
    embedder.embed_documents(["b"])
    embedder.embed_query("c")
    assert StubModel.created == ["BAAI/bge-small-en-v1.5"]


def test_documents_are_embedded_normalized_in_batches(stub):
    vectors = SentenceTransformerEmbedder().embed_documents(["a", "b"])
    assert vectors == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    texts, options = StubModel.calls[0]
    assert texts == ["a", "b"]
    assert options["normalize_embeddings"] is True and options["batch_size"] == 32


def test_bge_queries_get_the_search_prefix_but_documents_do_not(stub):
    embedder = SentenceTransformerEmbedder()
    embedder.embed_query("where is login")
    embedder.embed_documents(["def login(): pass"])
    assert StubModel.calls[0][1]["prompt"] == QUERY_PREFIX
    assert "prompt" not in StubModel.calls[1][1]


def test_other_models_get_no_prefix(stub):
    SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2").embed_query("x")
    assert StubModel.calls[0][1]["prompt"] is None


def test_model_can_be_chosen_with_an_environment_variable(stub, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "my/other-model")
    assert SentenceTransformerEmbedder().model_name == "my/other-model"


def test_chunk_text_includes_location_and_name():
    assert chunk_to_text("auth.py", "method", "Auth.login", "code") == "auth.py\nmethod Auth.login\ncode"
    assert chunk_to_text("notes.md", "text", None, "hello") == "notes.md\ntext\nhello"


def test_get_embedder_is_shared(monkeypatch):
    monkeypatch.undo()  # undo the fake from conftest, to test the real function
    monkeypatch.setattr(embeddings, "_embedder", None)
    assert embeddings.get_embedder() is embeddings.get_embedder()
