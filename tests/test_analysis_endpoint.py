import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.analysis import ruff_runner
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
    return client.post("/repositories/upload", files={"file": ("p.zip", buffer.getvalue())}).json()["repo_id"]


PROJECT = {
    "proj/app.py": "import os\n\n\ndef run(x):\n    return eval(x) + missing\n",
    "proj/tests/test_app.py": "def test_x():\n    assert True\n",
    "proj/README.md": "# demo\n",
}


def test_analysis_finds_problems_and_findings_can_be_read(client):
    repo_id = upload(client, PROJECT)
    body = client.post(f"/repositories/{repo_id}/analysis").json()
    assert body["tool"] == "ruff" and body["python_files"] == 2 and body["truncated"] is False
    assert body["summary"]["by_severity"] == {"high": 1, "medium": 1, "low": 1}
    assert "not a proof" in body["note"]

    listing = client.get(f"/repositories/{repo_id}/findings").json()
    assert [(f["rule_id"], f["file_path"], f["start_line"]) for f in listing["findings"]] == [
        ("F821", "app.py", 5), ("S307", "app.py", 5), ("F401", "app.py", 1),
    ]
    first = listing["findings"][0]
    assert first["evidence_level"] == "tool_warning" and "missing" in first["message"]
    assert "5 |     return eval(x) + missing" in first["snippet"]


def test_filters_on_the_findings_endpoint(client):
    repo_id = upload(client, PROJECT)
    client.post(f"/repositories/{repo_id}/analysis")
    url = f"/repositories/{repo_id}/findings"
    assert [f["rule_id"] for f in client.get(url, params={"severity": "high"}).json()["findings"]] == ["F821"]
    assert [f["rule_id"] for f in client.get(url, params={"category": "security"}).json()["findings"]] == ["S307"]
    assert len(client.get(url, params={"rule": "F401"}).json()["findings"]) == 1
    assert len(client.get(url, params={"limit": 1}).json()["findings"]) == 1
    assert client.get(url, params={"severity": "urgent"}).status_code == 422


def test_running_analysis_again_replaces_instead_of_duplicating(client):
    repo_id = upload(client, PROJECT)
    for _ in range(3):
        client.post(f"/repositories/{repo_id}/analysis")
    assert client.get(f"/repositories/{repo_id}/findings").json()["summary"]["total"] == 3


def test_findings_are_empty_before_analysis_is_run(client):
    repo_id = upload(client, PROJECT)
    assert client.get(f"/repositories/{repo_id}/findings").json() == {
        "summary": {"total": 0, "by_severity": {}, "top_rules": []}, "findings": []}


def test_repository_without_python_says_nothing_was_checked(client):
    repo_id = upload(client, {"site/index.html": "<p>hi</p>", "site/app.js": "eval('1')"})
    body = client.post(f"/repositories/{repo_id}/analysis").json()
    assert body["python_files"] == 0 and body["summary"]["total"] == 0 and "nothing was checked" in body["note"]


def test_errors(client, monkeypatch, tmp_path):
    assert client.post("/repositories/nope/analysis").status_code == 404
    assert client.get("/repositories/nope/findings").status_code == 404
    repo_id = upload(client, PROJECT)

    def broken(root):
        raise ruff_runner.AnalysisError("Ruff is not installed. Run: python -m pip install -r requirements.txt")

    monkeypatch.setattr(ruff_runner, "run_ruff", broken)
    response = client.post(f"/repositories/{repo_id}/analysis")
    assert response.status_code == 500 and "not installed" in response.json()["detail"]

    import shutil
    shutil.rmtree(tmp_path / "repos" / repo_id)
    assert client.post(f"/repositories/{repo_id}/analysis").status_code == 410
