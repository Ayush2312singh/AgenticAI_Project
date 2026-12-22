import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.api import repositories
from backend.api.main import app
from backend.database import db
from backend.retrieval import embeddings


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "DATA_DIR", tmp_path)
    return TestClient(app)


PROJECT = {
    "shop/accounts.py": "def login(user, password):\n    return check(user, password)\n",
    "shop/orders.py": "def create_order(cart):\n    return {'items': cart}\n",
    "shop/README.md": "# Shop\n\nA small shop.\n",
}


def upload(client, files=PROJECT):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    response = client.post("/repositories/upload", files={"file": ("p.zip", buffer.getvalue())})
    assert response.status_code == 200
    return response.json()


def search(client, repo_id, q, **params):
    return client.get(f"/repositories/{repo_id}/search", params={"q": q, **params})


def test_upload_starts_embedding_and_it_finishes(client):
    body = upload(client)
    assert body["embedding_status"] == "pending"
    status = client.get(f"/repositories/{body['repo_id']}/embedding").json()
    assert status["status"] == "done"
    assert status["chunks_done"] == status["chunks_total"] == body["code_index"]["chunks"]
    assert status["model"] == "fake-test-model"


def test_semantic_search_finds_by_meaning_where_keywords_cannot(client):
    repo_id = upload(client)["repo_id"]
    # Nothing in the code says "authenticate": only "login" does.
    assert search(client, repo_id, "authenticate", mode="keyword").json()["results"] == []

    semantic = search(client, repo_id, "authenticate", mode="semantic").json()
    top = semantic["results"][0]
    assert (top["file_path"], top["name"]) == ("accounts.py", "login")
    assert top["found_by"] == ["semantic"] and top["semantic_distance"] is not None
    assert semantic["mode_used"] == "semantic"


def test_hybrid_combines_both_and_marks_who_found_what(client):
    repo_id = upload(client)["repo_id"]
    body = search(client, repo_id, "login").json()
    assert body["mode_requested"] == "hybrid" and body["mode_used"] == "hybrid" and body["note"] is None
    top = body["results"][0]
    assert (top["file_path"], top["name"]) == ("accounts.py", "login")
    assert top["found_by"] == ["keyword", "semantic"]
    assert top["start_line"] == 1 and "check(user" in top["content"]


def test_hybrid_falls_back_to_keywords_while_embedding_is_not_ready(client, tmp_path):
    repo_id = upload(client)["repo_id"]
    db.set_embedding_status(tmp_path / "app.db", repo_id, "running")
    body = search(client, repo_id, "login").json()
    assert body["mode_used"] == "keyword"
    assert "not ready" in body["note"] and "running" in body["note"]
    assert body["results"][0]["name"] == "login"


def test_semantic_mode_says_so_when_not_ready(client, tmp_path):
    repo_id = upload(client)["repo_id"]
    db.set_embedding_status(tmp_path / "app.db", repo_id, "running")
    assert search(client, repo_id, "login", mode="semantic").status_code == 409


def test_failed_embedding_does_not_break_upload_or_search(client, monkeypatch):
    class Broken:
        model_name = "broken"

        def embed_documents(self, texts):
            raise RuntimeError("no internet")

    monkeypatch.setattr(embeddings, "get_embedder", lambda: Broken())
    repo_id = upload(client)["repo_id"]
    status = client.get(f"/repositories/{repo_id}/embedding").json()
    assert status["status"] == "failed" and "no internet" in status["error"]
    body = search(client, repo_id, "login").json()
    assert body["mode_used"] == "keyword" and body["results"][0]["name"] == "login"


def test_embedding_can_be_restarted_after_a_failure(client, monkeypatch):
    good = embeddings.get_embedder()
    monkeypatch.setattr(embeddings, "get_embedder", lambda: type("B", (), {"model_name": "b", "embed_documents": lambda s, t: 1 / 0})())
    repo_id = upload(client)["repo_id"]
    assert client.get(f"/repositories/{repo_id}/embedding").json()["status"] == "failed"

    monkeypatch.setattr(embeddings, "get_embedder", lambda: good)
    assert client.post(f"/repositories/{repo_id}/embedding").status_code == 200
    assert client.get(f"/repositories/{repo_id}/embedding").json()["status"] == "done"
    assert search(client, repo_id, "authenticate", mode="semantic").status_code == 200


def test_cannot_start_a_second_job_while_one_is_running(client, tmp_path):
    repo_id = upload(client)["repo_id"]
    db.set_embedding_status(tmp_path / "app.db", repo_id, "running")  # "running" with a fresh timestamp
    assert client.post(f"/repositories/{repo_id}/embedding").status_code == 409


def test_unknown_repository_and_bad_mode(client):
    assert client.get("/repositories/nope/embedding").status_code == 404
    assert client.post("/repositories/nope/embedding").status_code == 404
    repo_id = upload(client)["repo_id"]
    assert search(client, repo_id, "x", mode="magic").status_code == 422
