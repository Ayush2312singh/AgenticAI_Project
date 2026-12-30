import pytest

from backend.database import db
from backend.sandbox.models import SandboxResult, TestOutcome


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "t.db"
    db.save_repository(path, "r1", "zip", "x.zip", 0, [])
    return path


def test_save_and_read_a_run(db_path):
    result = SandboxResult("completed", 1, passed=1, failed=1,
                           tests=[TestOutcome("t::ok", "passed", ""), TestOutcome("t::bad", "failed", "assert 1==2")])
    run_id = db.save_test_run(db_path, "r1", result)
    run = db.get_test_run(db_path, "r1", run_id)
    assert (run["status"], run["passed"], run["failed"]) == ("completed", 1, 1)
    assert [t["node_id"] for t in run["tests"]] == ["t::ok", "t::bad"]


def test_runs_are_kept_apart_by_repository(db_path):
    db.save_repository(db_path, "r2", "zip", "y.zip", 0, [])
    run_id = db.save_test_run(db_path, "r1", SandboxResult("all_passed", 0, passed=1))
    assert db.get_test_run(db_path, "r2", run_id) is None
    assert db.get_test_run(db_path, "r1", run_id) is not None


def test_list_runs_newest_first(db_path):
    first = db.save_test_run(db_path, "r1", SandboxResult("all_passed", 0))
    second = db.save_test_run(db_path, "r1", SandboxResult("completed", 1, failed=1))
    assert [r["run_id"] for r in db.list_test_runs(db_path, "r1")] == [second, first]


def test_confirming_and_refuting_a_finding(db_path):
    from backend.analysis.ruff_runner import Finding
    db.replace_findings(db_path, "r1", "ruff", [Finding("ruff", "F821", "high", "bug-risk", "tool_warning", "a.py", 1, 1, "m", "s")])
    [finding] = db.list_findings(db_path, "r1")
    run_id = db.save_test_run(db_path, "r1", SandboxResult("completed", 1, failed=1))

    assert db.mark_finding_confirmed(db_path, "r1", finding["finding_id"], run_id, True) is True
    assert db.get_finding(db_path, "r1", finding["finding_id"])["evidence_level"] == "confirmed"

    assert db.mark_finding_confirmed(db_path, "r1", finding["finding_id"], run_id, False) is True
    assert db.get_finding(db_path, "r1", finding["finding_id"])["evidence_level"] == "refuted"


def test_confirming_an_unknown_finding_fails_quietly(db_path):
    run_id = db.save_test_run(db_path, "r1", SandboxResult("all_passed", 0))
    assert db.mark_finding_confirmed(db_path, "r1", 999, run_id, True) is False
