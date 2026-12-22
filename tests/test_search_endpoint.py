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


def upload(client, files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    response = client.post("/repositories/upload", files={"file": ("p.zip", buffer.getvalue())})
    assert response.status_code == 200
    return response.json()["repo_id"]


PROJECT = {
    "shop/auth.py": "import hashlib\n\n\nclass AuthService:\n    def login(self, user, password):\n        return hashlib.sha256(password)\n",
    "shop/orders.py": "def create_order(cart):\n    return {'items': cart}\n",
    "shop/README.md": "# Shop\n\nA small shop with login and orders.\n",
    "shop/logo.png": "\x00\x01 binary-looking",
    "shop/.env": "SECRET_KEY=hunter2",
}


def test_search_finds_code_with_file_and_line(client):
    repo_id = upload(client, PROJECT)
    body = client.get(f"/repositories/{repo_id}/search", params={"q": "where is login implemented?", "mode": "keyword"}).json()
    assert body["query"] == "where is login implemented?"
    top = body["results"][0]
    assert (top["file_path"], top["name"], top["kind"]) == ("auth.py", "AuthService.login", "method")
    assert (top["start_line"], top["end_line"]) == (5, 6)
    assert "hashlib.sha256" in top["content"]


def test_secrets_and_binary_files_are_not_searchable(client):
    repo_id = upload(client, PROJECT)
    for word in ["hunter2", "SECRET_KEY", "binary"]:
        for mode in ["keyword", "hybrid"]:
            results = client.get(f"/repositories/{repo_id}/search", params={"q": word, "mode": mode}).json()["results"]
            assert not any(word in result["content"] for result in results)
        assert client.get(f"/repositories/{repo_id}/search", params={"q": word, "mode": "keyword"}).json()["results"] == []


def test_search_validation_and_404(client):
    repo_id = upload(client, PROJECT)
    assert client.get(f"/repositories/{repo_id}/search").status_code == 422
    assert client.get(f"/repositories/{repo_id}/search", params={"q": "x", "limit": 0}).status_code == 422
    assert client.get(f"/repositories/{repo_id}/search", params={"q": "the is a", "mode": "keyword"}).json()["results"] == []
    assert client.get("/repositories/nope/search", params={"q": "login"}).status_code == 404
