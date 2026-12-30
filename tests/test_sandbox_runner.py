import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from backend.sandbox import runner
from backend.sandbox.runner import SandboxUnavailable, run_tests

TAGS = {"failed": "failure", "error": "error", "skipped": "skipped"}


class FakeDocker:
    def __init__(self, info_ok=True, image_ok=True, on_run=None):
        self.info_ok, self.image_ok, self.on_run = info_ok, image_ok, on_run
        self.calls = []

    def __call__(self, command, capture_output, timeout):
        self.calls.append(command)
        if command[:2] == ["docker", "info"]:
            return subprocess.CompletedProcess(command, 0 if self.info_ok else 1, b"", b"")
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 0 if self.image_ok else 1, b"", b"")
        if command[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(command, 0, b"", b"")
        if command[:2] == ["docker", "run"]:
            code, stdout = self.on_run(command) if self.on_run else (5, b"no tests ran")
            return subprocess.CompletedProcess(command, code, stdout, b"")
        raise AssertionError(f"unexpected command: {command}")


@pytest.fixture
def fake_docker(monkeypatch):
    def install(**options):
        fake = FakeDocker(**options)
        monkeypatch.setattr(runner.subprocess, "run", fake)
        return fake

    return install


def junit(*cases):
    """Build a pytest-style JUnit report. cases = (name, outcome, message)."""
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", name="pytest")
    for name, outcome, message in cases:
        case = ET.SubElement(suite, "testcase", classname="tests.test_a", name=name)
        if outcome in TAGS:
            ET.SubElement(case, TAGS[outcome], message=message)
    return ET.tostring(root)


def write_report(command, content: bytes):
    for part in command:
        if part.endswith(":/report"):
            Path(part.split(":/report")[0], runner.REPORT_NAME).write_bytes(content)
            return


def test_docker_not_installed(monkeypatch, tmp_path):
    def missing(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(runner.subprocess, "run", missing)
    with pytest.raises(SandboxUnavailable, match="not installed"):
        run_tests(tmp_path)


def test_docker_installed_but_not_running(fake_docker, tmp_path):
    fake_docker(info_ok=False)
    with pytest.raises(SandboxUnavailable, match="not running"):
        run_tests(tmp_path)


def test_image_not_built(fake_docker, tmp_path):
    fake_docker(image_ok=False)
    with pytest.raises(SandboxUnavailable, match="build_sandbox"):
        run_tests(tmp_path)


def test_all_tests_passed(fake_docker, tmp_path):
    def on_run(command):
        write_report(command, junit(("test_ok", "passed", ""), ("test_other", "passed", "")))
        return 0, b"2 passed"

    fake_docker(on_run=on_run)
    result = run_tests(tmp_path)
    assert (result.status, result.exit_code, result.passed, result.failed) == ("all_passed", 0, 2, 0)
    assert {t.node_id for t in result.tests} == {"tests.test_a::test_ok", "tests.test_a::test_other"}


def test_failed_test_carries_its_message(fake_docker, tmp_path):
    def on_run(command):
        write_report(command, junit(("test_ok", "passed", ""), ("test_bad", "failed", "assert 1 == 2")))
        return 1, b"1 failed, 1 passed"

    fake_docker(on_run=on_run)
    result = run_tests(tmp_path)
    assert (result.status, result.passed, result.failed) == ("completed", 1, 1)
    bad = next(t for t in result.tests if t.node_id.endswith("test_bad"))
    assert bad.outcome == "failed" and "assert 1 == 2" in bad.message


def test_fixture_setup_error_counts_as_error_not_pass(fake_docker, tmp_path):
    def on_run(command):
        write_report(command, junit(("test_needs_db", "error", "fixture 'db' not found")))
        return 1, b"1 error"

    fake_docker(on_run=on_run)
    result = run_tests(tmp_path)
    assert (result.status, result.errors, result.passed) == ("completed", 1, 0)


def test_no_tests_in_project(fake_docker, tmp_path):
    fake_docker(on_run=lambda command: (5, b"no tests ran"))
    assert run_tests(tmp_path).status == "no_tests_found"


def test_import_errors_stop_collection(fake_docker, tmp_path):
    fake_docker(on_run=lambda command: (2, b"ImportError: cannot import name 'thing'" * 300))
    result = run_tests(tmp_path)
    assert result.status == "collection_error"
    assert len(result.stdout_tail) <= runner.MAX_STDOUT_TAIL_CHARS
    assert result.stdout_tail.endswith("thing'")


def test_usage_error_shows_pytest_output(fake_docker, tmp_path):
    fake_docker(on_run=lambda command: (4, b"error: unrecognized arguments: --report-log"))
    result = run_tests(tmp_path)
    assert result.status == "usage_error" and "unrecognized arguments" in result.stdout_tail


def test_resource_limit_reported_plainly(fake_docker, tmp_path):
    fake_docker(on_run=lambda command: (137, b""))
    result = run_tests(tmp_path)
    assert result.status == "resource_limit" and runner.MEMORY_LIMIT in result.detail


def test_timeout_stops_the_container(fake_docker, tmp_path):
    def on_run(command):
        raise subprocess.TimeoutExpired(command, 1)

    fake = fake_docker(on_run=on_run)
    result = run_tests(tmp_path, timeout_seconds=1)
    assert result.status == "timeout" and result.exit_code is None
    removed = [c for c in fake.calls if c[:2] == ["docker", "rm"]]
    assert len(removed) == 1 and removed[0][-1].startswith("agentic-run-")


def test_missing_report_is_not_success(fake_docker, tmp_path):
    fake_docker(on_run=lambda command: (0, b"output but no report"))
    assert run_tests(tmp_path).status == "report_missing"


def test_unreadable_report_is_not_success(fake_docker, tmp_path):
    def on_run(command):
        write_report(command, b"this is not xml")
        return 0, b"output"

    fake_docker(on_run=on_run)
    assert run_tests(tmp_path).status == "report_missing"


@pytest.mark.parametrize("bad_path", ["../outside.py", "/etc/passwd", "a/../../b.py", "--network=bridge", "-k; rm -rf /"])
def test_dangerous_test_paths_are_refused_before_docker_is_touched(tmp_path, monkeypatch, bad_path):
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("docker must not be called"))
    with pytest.raises(ValueError):
        run_tests(tmp_path, test_path=bad_path)


def test_docker_command_has_every_isolation_flag(fake_docker, tmp_path):
    fake = fake_docker(on_run=lambda command: (5, b""))
    run_tests(tmp_path)
    command = next(c for c in fake.calls if c[:2] == ["docker", "run"])
    assert "--rm" in command
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--memory") + 1] == runner.MEMORY_LIMIT
    assert command[command.index("--cpus") + 1] == runner.CPU_LIMIT
    assert "--read-only" in command and "no-new-privileges" in command
    assert "--pids-limit" in command
    assert any(part.startswith(str(tmp_path)) and part.endswith(f":{runner.CONTAINER_WORKDIR}:ro") for part in command)
    assert "--junitxml" in command and "--report-log" not in command
    assert runner.IMAGE in command


def test_chosen_test_file_is_passed_to_pytest(fake_docker, tmp_path):
    fake = fake_docker(on_run=lambda command: (5, b""))
    run_tests(tmp_path, test_path="tests/test_app.py")
    assert next(c for c in fake.calls if c[:2] == ["docker", "run"])[-1] == "tests/test_app.py"