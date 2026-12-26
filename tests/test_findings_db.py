import pytest

from backend.analysis.ruff_runner import Finding
from backend.database import db


def finding(rule, severity, path="a.py", line=1, category="bug-risk", tool="ruff"):
    return Finding(tool, rule, severity, category, "tool_warning", path, line, line, f"{rule} message", f"{line} | code")


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "t.db"
    db.save_repository(path, "r1", "zip", "x.zip", 0, [])
    db.save_repository(path, "r2", "zip", "y.zip", 0, [])
    db.replace_findings(path, "r1", "ruff", [
        finding("F401", "low", "b.py", 3, "hygiene"), finding("F821", "high", "b.py", 9), finding("B006", "medium", "a.py", 5),
        finding("F821", "high", "a.py", 2), finding("S307", "medium", "c.py", 1, "security"),
    ])
    db.replace_findings(path, "r2", "ruff", [finding("F401", "low")])
    return path


def test_most_serious_first_then_by_file_and_line(db_path):
    order = [(f["severity"], f["file_path"], f["start_line"]) for f in db.list_findings(db_path, "r1")]
    assert order == [("high", "a.py", 2), ("high", "b.py", 9), ("medium", "a.py", 5), ("medium", "c.py", 1), ("low", "b.py", 3)]


def test_filters(db_path):
    assert len(db.list_findings(db_path, "r1", severity="high")) == 2
    assert [f["rule_id"] for f in db.list_findings(db_path, "r1", category="security")] == ["S307"]
    assert len(db.list_findings(db_path, "r1", rule="F821", file="b.py")) == 1
    assert len(db.list_findings(db_path, "r1", limit=2)) == 2
    assert db.list_findings(db_path, "r1", tool="semgrep") == []


def test_repositories_are_kept_apart(db_path):
    assert len(db.list_findings(db_path, "r2")) == 1 and db.list_findings(db_path, "nope") == []


def test_replacing_removes_the_tools_old_findings_only(db_path):
    db.replace_findings(db_path, "r1", "semgrep", [finding("x", "low", tool="semgrep")])
    db.replace_findings(db_path, "r1", "ruff", [finding("F821", "high")])
    assert sorted(f["tool"] for f in db.list_findings(db_path, "r1")) == ["ruff", "semgrep"]
    assert len(db.list_findings(db_path, "r2")) == 1


def test_summary_counts(db_path):
    summary = db.findings_summary(db_path, "r1")
    assert summary["total"] == 5 and summary["by_severity"] == {"high": 2, "medium": 2, "low": 1}
    assert summary["top_rules"][0] == {"rule_id": "F821", "severity": "high", "count": 2}
    assert db.findings_summary(db_path, "nope") == {"total": 0, "by_severity": {}, "top_rules": []}


def test_text_in_filters_is_not_treated_as_sql(db_path):
    assert db.list_findings(db_path, "r1", rule="F821' OR '1'='1") == []
    assert len(db.list_findings(db_path, "r1")) == 5
