import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.api import repositories
from backend.api.main import app
from backend.sandbox.models import SandboxResult, TestOutcome
from backend.sandbox.runner import SandboxUnavailable


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "DATA_DIR", tmp_path)
    return TestClient(app)


def upload(client):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("proj/app.py", "def add(a, b):\n    return a + b\n")
        archive.writestr("proj/tests/test_app.py", "def test_add():\n    assert 1 + 1 == 2\n")
    return client.post("/repositories/upload", files={"file": ("p.zip", buffer.getvalue())}).json()["repo_id"]


def test_running_tests_saves_and_returns_the_result(client, monkeypatch):
    repo_id = upload(client)
    fake = SandboxResult("all_passed", 0, passed=1, tests=[TestOutcome("tests/test_app.py::test_add", "passed", "")])
    monkeypatch.setattr(repositories.sandbox_runner, "run_tests", lambda root, path: fake)
    body = client.post(f"/repositories/{repo_id}/tests").json()
    assert body["status"] == "all_passed" and body["passed"] == 1 and "run_id" in body

    run = client.get(f"/repositories/{repo_id}/tests/{body['run_id']}").json()
    assert run["status"] == "all_passed" and run["tests"][0]["node_id"] == "tests/test_app.py::test_add"
    assert client.get(f"/repositories/{repo_id}/tests").json()["runs"][0]["run_id"] == body["run_id"]


def test_docker_not_ready_gives_a_clear_503_not_a_crash(client, monkeypatch):
    repo_id = upload(client)

    def unavailable(root, path):
        raise SandboxUnavailable("Docker is installed but not running. Start Docker Desktop and wait for it to say \"Engine running\".")

    monkeypatch.setattr(repositories.sandbox_runner, "run_tests", unavailable)
    response = client.post(f"/repositories/{repo_id}/tests")
    assert response.status_code == 503 and "Docker Desktop" in response.json()["detail"]


def test_a_dangerous_test_path_is_rejected_before_anything_runs(client, monkeypatch):
    repo_id = upload(client)
    monkeypatch.setattr(repositories.sandbox_runner, "run_tests",
                        lambda root, path: pytest.fail("should not be called"))
    response = client.post(f"/repositories/{repo_id}/tests", json={"test_path": "../../etc/passwd"})
    assert response.status_code == 422


def test_unknown_run_or_repository(client):
    repo_id = upload(client)
    assert client.get(f"/repositories/{repo_id}/tests/99999").status_code == 404
    assert client.get("/repositories/nope/tests").status_code == 404
    assert client.post("/repositories/nope/tests").status_code == 404


def test_deleted_repository_files_give_410(client, tmp_path):
    import shutil

    repo_id = upload(client)
    shutil.rmtree(tmp_path / "repos" / repo_id)
    assert client.post(f"/repositories/{repo_id}/tests").status_code == 410


def test_confirming_a_finding_with_a_real_test_run(client, monkeypatch):
    repo_id = upload(client)
    client.post(f"/repositories/{repo_id}/analysis")
    findings = client.get(f"/repositories/{repo_id}/findings").json()["findings"]
    fake = SandboxResult("completed", 1, failed=1, tests=[TestOutcome("t::x", "failed", "boom")])
    monkeypatch.setattr(repositories.sandbox_runner, "run_tests", lambda root, path: fake)
    run_id = client.post(f"/repositories/{repo_id}/tests").json()["run_id"]

    if findings:
        finding_id = findings[0]["finding_id"]
        body = client.post(
            f"/repositories/{repo_id}/findings/{finding_id}/confirm",
            params={"run_id": run_id, "confirmed": "true"},
        ).json()
        assert body["evidence_level"] == "confirmed"

    assert client.post(f"/repositories/{repo_id}/findings/999999/confirm",
                       params={"run_id": run_id, "confirmed": "true"}).status_code == 404
    assert client.post(f"/repositories/{repo_id}/findings/1/confirm",
                       params={"run_id": 999999, "confirmed": "true"}).status_code == 404
