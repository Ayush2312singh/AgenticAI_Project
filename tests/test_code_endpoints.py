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
    return response.json()


PROJECT = {
    "proj/auth.py": "import hashlib\n\nclass AuthService:\n    def login(self, user):\n        pass\n",
    "proj/utils.py": "from proj.auth import AuthService\n\ndef helper():\n    pass\n",
    "proj/broken.py": "def oops(:\n",
    "proj/app.js": "function x() {}\n",
}


def test_upload_reports_code_index(client):
    body = upload(client, PROJECT)
    assert body["code_index"] == {
        "files_parsed": 3,
        "files_with_syntax_errors": 1,
        "files_failed": 0,
        "symbols": 4,
        "imports": 2,
        "chunks": 7,
    }


def test_symbols_endpoint_and_filters(client):
    repo_id = upload(client, PROJECT)["repo_id"]
    url = f"/repositories/{repo_id}/symbols"
    everything = client.get(url).json()["symbols"]
    assert [(s["file_path"], s["qualified_name"]) for s in everything] == [
        ("auth.py", "AuthService"),
        ("auth.py", "AuthService.login"),
        ("broken.py", "oops"),  # Tree-sitter still finds code in a file with a syntax error
        ("utils.py", "helper"),
    ]
    login = client.get(url, params={"name": "login"}).json()["symbols"]
    assert [(s["kind"], s["start_line"], s["signature"]) for s in login] == [("method", 4, "def login(self, user):")]
    assert len(client.get(url, params={"kind": "class"}).json()["symbols"]) == 1
    assert len(client.get(url, params={"file": "utils.py"}).json()["symbols"]) == 1


def test_imports_endpoint(client):
    repo_id = upload(client, PROJECT)["repo_id"]
    url = f"/repositories/{repo_id}/imports"
    imports = client.get(url).json()["imports"]
    assert [(i["file_path"], i["module"], i["name"]) for i in imports] == [
        ("auth.py", "hashlib", None),
        ("utils.py", "proj.auth", "AuthService"),
    ]
    assert len(client.get(url, params={"file": "auth.py"}).json()["imports"]) == 1


def test_limit_is_validated(client):
    repo_id = upload(client, PROJECT)["repo_id"]
    assert client.get(f"/repositories/{repo_id}/symbols", params={"limit": 0}).status_code == 422
    assert client.get(f"/repositories/{repo_id}/symbols", params={"limit": 1}).json()["symbols"][0]["name"] == "AuthService"


def test_unknown_repository_gives_404(client):
    assert client.get("/repositories/nope/symbols").status_code == 404
    assert client.get("/repositories/nope/imports").status_code == 404
