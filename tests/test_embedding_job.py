import pytest

from backend.code_intelligence.models import Chunk
from backend.database import db
from backend.retrieval import embedding_job, embeddings, vector_store


@pytest.fixture
def setup(tmp_path):
    db_path, chroma_dir = tmp_path / "t.db", tmp_path / "chroma"
    chunks = [Chunk(f"f{i}.py", "Python", "function", f"func_{i}", 1, 2, f"def func_{i}(): pass") for i in range(5)]
    db.save_repository(db_path, "r1", "zip", "x.zip", 0, [], chunks=chunks)
    return db_path, chroma_dir


def test_job_embeds_every_chunk_in_batches(setup, monkeypatch):
    db_path, chroma_dir = setup
    monkeypatch.setattr(embedding_job, "BATCH_SIZE", 2)  # 5 chunks -> 3 batches
    embedding_job.embed_repository(db_path, chroma_dir, "r1")
    status = db.get_embedding_status(db_path, "r1")
    assert (status["status"], status["chunks_total"], status["chunks_done"]) == ("done", 5, 5)
    assert status["model"] == "fake-test-model" and status["error"] is None
    vector = embeddings.get_embedder().embed_query("func_3")
    assert len(vector_store.search_vectors(chroma_dir, "r1", vector, 50)) == 5


def test_failure_is_recorded_not_raised(setup, monkeypatch):
    db_path, chroma_dir = setup

    class Broken:
        model_name = "broken"

        def embed_documents(self, texts):
            raise RuntimeError("model could not be downloaded")

    monkeypatch.setattr(embeddings, "get_embedder", lambda: Broken())
    embedding_job.embed_repository(db_path, chroma_dir, "r1")
    status = db.get_embedding_status(db_path, "r1")
    assert status["status"] == "failed"
    assert "model could not be downloaded" in status["error"]


def test_rerun_after_failure_works_and_does_not_duplicate(setup, monkeypatch):
    db_path, chroma_dir = setup
    good = embeddings.get_embedder()
    monkeypatch.setattr(embeddings, "get_embedder", lambda: type("B", (), {"model_name": "b", "embed_documents": lambda s, t: 1 / 0})())
    embedding_job.embed_repository(db_path, chroma_dir, "r1")
    assert db.get_embedding_status(db_path, "r1")["status"] == "failed"

    monkeypatch.setattr(embeddings, "get_embedder", lambda: good)
    embedding_job.embed_repository(db_path, chroma_dir, "r1")
    embedding_job.embed_repository(db_path, chroma_dir, "r1")  # twice: still 5 vectors
    status = db.get_embedding_status(db_path, "r1")
    assert (status["status"], status["error"]) == ("done", None)
    assert len(vector_store.search_vectors(chroma_dir, "r1", good.embed_query("x"), 50)) == 5


def test_repository_without_chunks_finishes_cleanly(tmp_path):
    db_path = tmp_path / "t.db"
    db.save_repository(db_path, "empty", "zip", "x.zip", 0, [])
    embedding_job.embed_repository(db_path, tmp_path / "chroma", "empty")
    assert db.get_embedding_status(db_path, "empty")["status"] == "done"


def test_status_functions_keep_old_values_when_not_given(tmp_path):
    db_path = tmp_path / "t.db"
    db.save_repository(db_path, "r1", "zip", "x.zip", 0, [])
    assert db.get_embedding_status(db_path, "r1") is None
    db.set_embedding_status(db_path, "r1", "running", model="m", total=10, done=0)
    db.set_embedding_status(db_path, "r1", "running", done=4)
    status = db.get_embedding_status(db_path, "r1")
    assert (status["model"], status["chunks_total"], status["chunks_done"]) == ("m", 10, 4)
