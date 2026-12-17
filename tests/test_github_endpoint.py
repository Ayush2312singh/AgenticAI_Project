import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.api import repositories
from backend.api.main import app
from backend.ingestion.github import GitHubError


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "DATA_DIR", tmp_path)
    return TestClient(app)


def fake_download_factory(files):
    def fake_download(owner, repo, branch, destination):
        with zipfile.ZipFile(destination, "w") as archive:
            for name, text in files.items():
                archive.writestr(name, text)

    return fake_download


def test_github_import_works(client, tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "download_github_zip", fake_download_factory({"r-1/app.py": "x", "r-1/.env": "K=1"}))
    response = client.post("/repositories/github", json={"url": "https://github.com/octocat/Hello-World"})
    assert response.status_code == 200
    body = response.json()
    assert body["files_extracted"] == 1
    assert body["skipped_reasons"] == {"possible secret": 1}
    assert (tmp_path / "repos" / body["repo_id"] / "r-1" / "app.py").exists()
    assert list((tmp_path / "uploads").iterdir()) == []


def test_github_import_rejects_bad_url(client):
    response = client.post("/repositories/github", json={"url": "https://evil.com/a/b"})
    assert response.status_code == 400


def test_github_import_passes_github_errors_through(client, monkeypatch):
    def failing(owner, repo, branch, destination):
        raise GitHubError("Repository or branch not found", 404)

    monkeypatch.setattr(repositories, "download_github_zip", failing)
    response = client.post("/repositories/github", json={"url": "https://github.com/a/b"})
    assert response.status_code == 404


def test_github_import_rejects_unsafe_zip(client, tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "download_github_zip", fake_download_factory({"../evil.py": "bad"}))
    response = client.post("/repositories/github", json={"url": "https://github.com/a/b"})
    assert response.status_code == 400
    assert list((tmp_path / "uploads").iterdir()) == []
