import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.api import repositories
from backend.api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Each test stores its data in its own temporary folder.
    monkeypatch.setattr(repositories, "DATA_DIR", tmp_path)
    return TestClient(app)


def zip_bytes(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def upload(client, content, filename="repo.zip"):
    return client.post("/repositories/upload", files={"file": (filename, content)})


def test_upload_valid_zip(client, tmp_path):
    response = upload(client, zip_bytes({"main.py": "x = 1", ".env": "KEY=1"}))
    assert response.status_code == 200
    body = response.json()
    assert body["files_extracted"] == 1
    assert body["files_skipped"] == 1
    assert body["skipped_reasons"] == {"possible secret": 1}
    assert (tmp_path / "repos" / body["repo_id"] / "main.py").read_text() == "x = 1"
    assert list((tmp_path / "uploads").iterdir()) == []  # temporary ZIP removed


def test_upload_rejects_unsafe_zip(client, tmp_path):
    response = upload(client, zip_bytes({"../evil.py": "bad"}))
    assert response.status_code == 400
    assert "Unsafe path" in response.json()["detail"]
    assert not (tmp_path / "repos").exists() or list((tmp_path / "repos").iterdir()) == []
    assert list((tmp_path / "uploads").iterdir()) == []


def test_upload_rejects_wrong_file_type(client):
    response = upload(client, b"hello", filename="notes.txt")
    assert response.status_code == 400


def test_upload_rejects_fake_zip(client):
    response = upload(client, b"this is not a zip")
    assert response.status_code == 400


def test_upload_rejects_too_large(client, tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "MAX_UPLOAD_BYTES", 10)
    response = upload(client, zip_bytes({"main.py": "x = 1"}))
    assert response.status_code == 413
    assert list((tmp_path / "uploads").iterdir()) == []
