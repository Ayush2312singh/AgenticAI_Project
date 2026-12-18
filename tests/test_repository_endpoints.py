import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.api import repositories
from backend.api.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "DATA_DIR", tmp_path)
    return TestClient(app)


def upload_project(client):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("project/main.py", "print(1)")
        archive.writestr("project/util.py", "x = 2")
        archive.writestr("project/README.md", "# Hi")
        archive.writestr("project/.env", "KEY=1")
    response = client.post("/repositories/upload", files={"file": ("project.zip", buffer.getvalue())})
    assert response.status_code == 200
    return response.json()


def test_upload_reports_languages(client):
    body = upload_project(client)
    assert body["files_extracted"] == 3
    assert body["languages"] == {"Python": 2, "Markdown": 1}


def test_list_and_get_repositories(client):
    repo_id = upload_project(client)["repo_id"]

    listing = client.get("/repositories").json()["repositories"]
    assert [repo["repo_id"] for repo in listing] == [repo_id]
    assert listing[0]["source_type"] == "zip"
    assert listing[0]["source_name"] == "project.zip"

    details = client.get(f"/repositories/{repo_id}").json()
    assert details["files_skipped"] == 1
    assert details["languages"][0]["language"] == "Python"


def test_file_listing_uses_paths_without_wrapper_folder(client):
    repo_id = upload_project(client)["repo_id"]
    files = client.get(f"/repositories/{repo_id}/files").json()["files"]
    assert [file["path"] for file in files] == ["README.md", "main.py", "util.py"]
    only_python = client.get(f"/repositories/{repo_id}/files", params={"language": "Python"}).json()["files"]
    assert [file["path"] for file in only_python] == ["main.py", "util.py"]


def test_unknown_repository_gives_404(client):
    assert client.get("/repositories/doesnotexist").status_code == 404
    assert client.get("/repositories/doesnotexist/files").status_code == 404


def test_empty_listing_before_any_upload(client):
    assert client.get("/repositories").json() == {"repositories": []}
