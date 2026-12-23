import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import repositories
from backend.api.main import app
from backend.database import db
from backend.evaluation.__main__ import main
from backend.evaluation.runner import (
    EvaluationError,
    evaluate,
    first_correct_rank,
    format_report,
    is_match,
    load_questions,
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(repositories, "DATA_DIR", tmp_path)
    return TestClient(app)


def upload(client):
    files = {
        "shop/accounts.py": "def login(user, password):\n    return check(user, password)\n",
        "shop/orders.py": "def create_order(cart):\n    return {'items': cart}\n",
        "shop/prices.py": "class PriceList:\n    def total(self, items):\n        return sum(items)\n",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return client.post("/repositories/upload", files={"file": ("p.zip", buffer.getvalue())}).json()["repo_id"]


QUESTIONS = [
    {"question": "login", "expected": [{"file": "accounts.py", "name": "login"}]},
    {"question": "authenticate", "expected": [{"file": "accounts.py", "name": "login"}]},
]


def result(path, name):
    return {"file_path": path, "name": name}


def test_matching_rules():
    expected = [{"file": "requests/utils.py", "name": "select_proxy"}]
    assert is_match(result("src/requests/utils.py", "select_proxy"), expected)
    assert not is_match(result("src/requests/myutils.py", "select_proxy"), [{"file": "utils.py", "name": "x"}])
    assert not is_match(result("src/requests/utils.py", "other"), expected)
    assert not is_match(result("tests/test_utils.py", "select_proxy"), expected)
    assert is_match(result("a/auth.py", "HTTPBasicAuth.__call__"), [{"file": "auth.py", "name": "HTTPBasicAuth"}])
    assert not is_match(result("a/auth.py", "HTTPBasicAuthX"), [{"file": "auth.py", "name": "HTTPBasicAuth"}])
    assert is_match(result("a/auth.py", None), [{"file": "auth.py"}])  # no name given: file is enough


def test_first_correct_rank():
    expected = [{"file": "a.py", "name": "f"}]
    results = [result("b.py", "f"), result("a.py", "g"), result("a.py", "f"), result("a.py", "f")]
    assert first_correct_rank(results, expected) == 3
    assert first_correct_rank(results[:2], expected) is None


def test_semantic_finds_by_meaning_where_keyword_cannot(client):
    report = evaluate(client, upload(client), QUESTIONS)
    ranks = {row["question"]: row["ranks"] for row in report["rows"]}
    assert ranks["login"] == {"keyword": 1, "semantic": 1, "hybrid": 1}
    assert ranks["authenticate"]["keyword"] is None and ranks["authenticate"]["semantic"] == 1
    assert report["summary"]["keyword"]["hit@1"] == 0.5
    assert report["summary"]["semantic"]["hit@1"] == 1.0
    assert report["summary"]["keyword"]["mrr"] == 0.5
    assert report["questions"] == 2 and report["k"] == 10


def test_report_is_readable_plain_text(client):
    text = format_report(evaluate(client, upload(client), QUESTIONS))
    assert "2 questions, top 10 results each" in text
    assert "hit@1" in text and "MRR" in text
    assert any(line.startswith("keyword") for line in text.splitlines())
    assert "authenticate" in text and "-" in text
    text.encode("ascii")  # safe for any Windows console


def test_stops_instead_of_giving_misleading_numbers(client, tmp_path):
    repo_id = upload(client)
    with pytest.raises(EvaluationError, match="not found"):
        evaluate(client, "nope", QUESTIONS)
    db.set_embedding_status(tmp_path / "app.db", repo_id, "running")
    with pytest.raises(EvaluationError, match="not ready"):
        evaluate(client, repo_id, QUESTIONS)  # semantic mode answers 409
    with pytest.raises(EvaluationError, match="silently used keyword"):
        evaluate(client, repo_id, QUESTIONS, modes=("hybrid",))
    with pytest.raises(EvaluationError, match="between 3 and 50"):
        evaluate(client, repo_id, QUESTIONS, k=2)


def test_questions_file_validation(tmp_path):
    def write(content):
        path = tmp_path / "q.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    assert load_questions(write(QUESTIONS)) == QUESTIONS
    for bad in [[], {}, [{"question": "x"}], [{"question": "", "expected": [{"file": "a"}]}],
                [{"question": "x", "expected": []}], [{"question": "x", "expected": [{"name": "f"}]}],
                [{"question": "x", "expected": [{"file": "a", "name": 5}]}]]:
        with pytest.raises(ValueError):
            load_questions(write(bad))


def test_shipped_questions_file_is_valid():
    questions = load_questions(Path(__file__).resolve().parents[1] / "evaluation" / "requests_questions.json")
    assert len(questions) >= 20
    assert len({q["question"] for q in questions}) == len(questions)


def test_command_line_reports_problems_politely(capsys, tmp_path):
    assert main(["--repo", "x", "--questions", str(tmp_path / "missing.json")]) == 1
    assert "Could not read the questions file" in capsys.readouterr().out
    assert main(["--repo", "x", "--base-url", "http://127.0.0.1:9"]) == 2
    assert "Could not reach the server" in capsys.readouterr().out
