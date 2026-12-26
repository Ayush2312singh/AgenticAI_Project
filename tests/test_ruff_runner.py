import hashlib
import subprocess
from pathlib import Path

import pytest

from backend.analysis import ruff_runner
from backend.analysis.ruff_runner import AnalysisError, classify, run_ruff

BAD_CODE = '''import os


def add_item(item, items=[]):
    items.append(item)
    return items


def run(user_input):
    result = eval(user_input)
    password = "hunter2hunter2"
    return result + undefined_name
'''


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def by_rule(findings):
    return {f.rule_id: f for f in findings}


def fingerprint(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def test_finds_real_problems_with_lines_severity_and_category(tmp_path):
    write(tmp_path, {"app.py": BAD_CODE})
    findings, total = run_ruff(tmp_path)
    found = by_rule(findings)
    assert total == len(findings)
    assert (found["F821"].severity, found["F821"].category, found["F821"].start_line) == ("high", "bug-risk", 12)
    assert (found["B006"].severity, found["B006"].start_line) == ("medium", 4)
    assert (found["S307"].severity, found["S307"].category, found["S307"].start_line) == ("medium", "security", 10)
    assert found["F401"].severity == "low" and found["F401"].category == "hygiene"
    assert all(f.tool == "ruff" and f.evidence_level == "tool_warning" and f.file_path == "app.py" for f in findings)
    assert [f.severity for f in findings] == sorted((f.severity for f in findings), key={"high": 0, "medium": 1, "low": 2}.get)


def test_snippet_shows_numbered_lines_and_hides_secrets(tmp_path):
    write(tmp_path, {"app.py": BAD_CODE})
    found = by_rule(run_ruff(tmp_path)[0])
    assert "10 |     result = eval(user_input)" in found["S307"].snippet
    assert "hunter2hunter2" not in found["S105"].snippet and "[REDACTED]" in found["S105"].snippet


def test_comments_cannot_hide_findings(tmp_path):
    write(tmp_path, {"hidden.py": "import sys  # noqa\n"})
    assert [f.rule_id for f in run_ruff(tmp_path)[0]] == ["F401"]


def test_settings_inside_the_repository_are_ignored(tmp_path):
    write(tmp_path, {
        "app.py": "import os\n\nprint(missing)\n",
        "ruff.toml": '[lint]\nselect = []\nignore = ["ALL"]\n',
        "pyproject.toml": '[tool.ruff.lint]\nignore = ["F"]\n',
    })
    assert {f.rule_id for f in run_ruff(tmp_path)[0]} == {"F401", "F821"}


def test_test_files_do_not_drown_the_results(tmp_path):
    write(tmp_path, {"tests/test_app.py": "def test_x():\n    assert 1 == 1\n", "pkg/test_other.py": "def test_y():\n    assert True\n"})
    assert run_ruff(tmp_path)[0] == []


def test_syntax_errors_are_reported_once_per_line_as_high(tmp_path):
    write(tmp_path, {"broken.py": "def ok():\n    pass\n\ndef broken(:\n    pass\n"})
    findings, _ = run_ruff(tmp_path)
    assert len(findings) == 1
    assert (findings[0].rule_id, findings[0].severity, findings[0].start_line) == ("invalid-syntax", "high", 4)


def test_reexports_in_init_files_are_not_flagged_but_unused_imports_elsewhere_are(tmp_path):
    write(tmp_path, {"pkg/__init__.py": "from .core import run\n", "pkg/core.py": "import os\n\n\ndef run():\n    pass\n"})
    assert [(f.rule_id, f.file_path) for f in run_ruff(tmp_path)[0]] == [("F401", "pkg/core.py")]


def test_property_reads_are_low_severity_not_bugs(tmp_path):
    write(tmp_path, {"a.py": "def get(response):\n    response.content\n    return response\n"})
    [finding] = run_ruff(tmp_path)[0]
    assert (finding.rule_id, finding.severity) == ("B018", "low")


def test_clean_code_and_non_python_repositories_give_nothing(tmp_path):
    write(tmp_path, {"good.py": "def add(a, b):\n    return a + b\n", "README.md": "# hi\n", "app.js": "var x = eval('1');\n"})
    assert run_ruff(tmp_path) == ([], 0)


def test_paths_are_relative_with_forward_slashes(tmp_path):
    write(tmp_path / "wrapper", {"pkg/deep/mod.py": "import os\n"})
    findings, _ = run_ruff(tmp_path / "wrapper")
    assert findings[0].file_path == "pkg/deep/mod.py"


def test_the_repository_is_never_modified(tmp_path):
    write(tmp_path, {"app.py": BAD_CODE, "other.py": "import os, sys\n"})
    before = fingerprint(tmp_path)
    run_ruff(tmp_path)
    assert fingerprint(tmp_path) == before
    assert not (tmp_path / ".ruff_cache").exists()


def test_ruff_is_started_safely(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_must_not_leak_1234567890")
    seen = {}

    def fake_run(command, **options):
        seen["command"], seen["options"] = command, options
        return subprocess.CompletedProcess(command, 0, stdout=b"[]", stderr=b"")

    monkeypatch.setattr(ruff_runner.subprocess, "run", fake_run)
    run_ruff(tmp_path)
    assert "--fix" not in seen["command"] and "--ignore-noqa" in seen["command"]
    assert seen["command"][seen["command"].index("--config") + 1] == str(ruff_runner.CONFIG)
    assert seen["options"]["cwd"] == tmp_path.resolve() and seen["options"]["timeout"] == ruff_runner.TIMEOUT_SECONDS
    assert not seen["options"].get("shell")
    assert "GROQ_API_KEY" not in seen["options"]["env"]


@pytest.mark.parametrize(
    "outcome, message",
    [
        (subprocess.TimeoutExpired("ruff", 1), "longer than"),
        (OSError("no such file"), "Could not start"),
        (subprocess.CompletedProcess([], 2, b"", b"error: bad config"), "Ruff failed"),
        (subprocess.CompletedProcess([], 1, b"", b"No module named ruff"), "not installed"),
        (subprocess.CompletedProcess([], 0, b"not json", b""), "could not read"),
    ],
)
def test_problems_with_ruff_become_clear_errors(tmp_path, monkeypatch, outcome, message):
    def fake_run(command, **options):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(ruff_runner.subprocess, "run", fake_run)
    with pytest.raises(AnalysisError, match=message):
        run_ruff(tmp_path)


def test_results_are_capped(tmp_path, monkeypatch):
    write(tmp_path, {f"m{i}.py": "import os\n" for i in range(12)})
    monkeypatch.setattr(ruff_runner, "MAX_FINDINGS", 5)
    findings, total = run_ruff(tmp_path)
    assert (len(findings), total) == (5, 12)


@pytest.mark.parametrize(
    "code, expected",
    [
        ("invalid-syntax", ("high", "bug-risk")), ("E902", ("high", "bug-risk")), ("F821", ("high", "bug-risk")),
        ("F507", ("high", "bug-risk")), ("F706", ("high", "bug-risk")), ("PLE0101", ("high", "bug-risk")),
        ("F811", ("medium", "bug-risk")), ("B006", ("medium", "bug-risk")), ("S307", ("medium", "security")),
        ("S113", ("low", "security")), ("B018", ("low", "hygiene")), ("F401", ("low", "hygiene")), ("F841", ("low", "hygiene")),
    ],
)
def test_severity_rules(code, expected):
    assert classify(code) == expected


def test_ruff_version_is_reported():
    assert ruff_runner.ruff_version()[0].isdigit()
