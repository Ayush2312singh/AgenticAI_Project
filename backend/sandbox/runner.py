"""Run a project's own pytest suite inside an isolated Docker container.

An uploaded repository is untrusted code, so we never run its tests on the host. Each run:
  - has no network access (--network none)
  - sees the repository read-only, with one small writable /tmp
  - has fixed CPU, memory and process limits
  - runs as a non-root user
  - is removed afterwards, even on timeout
"""

import re
import subprocess
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

from backend.sandbox.models import SandboxResult, TestOutcome

IMAGE = "agentic-sandbox:py312"
CONTAINER_WORKDIR = "/work"
REPORT_NAME = "junit.xml"
DEFAULT_TIMEOUT_SECONDS = 180
PER_TEST_TIMEOUT_SECONDS = 30
MEMORY_LIMIT = "512m"
CPU_LIMIT = "1.0"
MAX_STDOUT_TAIL_CHARS = 4000
MAX_REPORT_BYTES = 5 * 1024 * 1024
MAX_MESSAGE_CHARS = 2000
SAFE_TEST_PATH = re.compile(r"^[^/\\][^\0]*$")
FAILURE_TAGS = {"failed": "failure", "error": "error", "skipped": "skipped"}


class SandboxUnavailable(Exception):
    """Docker or the sandbox image is not ready. Nothing was run; this is not a test result."""


def validate_test_path(test_path: str | None) -> None:
    if test_path is not None and (
        test_path.startswith("-") or not SAFE_TEST_PATH.match(test_path) or ".." in test_path.split("/")
    ):
        raise ValueError("test_path must be a plain path inside the repository")


def check_docker_available() -> None:
    try:
        done = subprocess.run(["docker", "info"], capture_output=True, timeout=15)
    except FileNotFoundError:
        raise SandboxUnavailable("Docker is not installed, or not on PATH. Install Docker Desktop and try again.")
    except subprocess.TimeoutExpired:
        raise SandboxUnavailable("Docker did not respond. Is Docker Desktop running?")
    if done.returncode != 0:
        raise SandboxUnavailable('Docker is installed but not running. Start Docker Desktop and wait for it to say "Engine running".')

    images = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=15)
    if images.returncode != 0:
        raise SandboxUnavailable(f'The sandbox image "{IMAGE}" was not found. Build it once with: .\\docker\\build_sandbox.ps1')


def _docker_command(repo_dir: Path, report_path: Path, test_path: str | None, name: str) -> list[str]:
    command = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--memory", MEMORY_LIMIT, "--cpus", CPU_LIMIT,
        "--pids-limit", "256",
        "--security-opt", "no-new-privileges",
        "--read-only",
        "--tmpfs", "/tmp:size=256m",
        "-v", f"{repo_dir}:{CONTAINER_WORKDIR}:ro",
        "-v", f"{report_path.parent}:/report",
        "-w", CONTAINER_WORKDIR,
        IMAGE,
        "python", "-m", "pytest",
        "--timeout", str(PER_TEST_TIMEOUT_SECONDS),
        "-p", "no:cacheprovider",
        "--junitxml", f"/report/{REPORT_NAME}",
    ]
    if test_path:
        command.append(test_path)
    return command


def _parse_junit(path: Path):
    """Read pytest's JUnit XML report. Returns (outcomes, passed, failed, errors, skipped), or None if unreadable."""
    if path.stat().st_size > MAX_REPORT_BYTES:
        return None
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    tests: list[TestOutcome] = []
    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for case in root.iter("testcase"):
        node_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        outcome, message = "passed", ""
        for label, tag in FAILURE_TAGS.items():
            element = case.find(tag)
            if element is not None:
                outcome = label
                message = f"{element.get('message') or ''}\n{element.text or ''}".strip()
                break
        counts[outcome] += 1
        tests.append(TestOutcome(node_id, outcome, message[:MAX_MESSAGE_CHARS]))
    return tests, counts["passed"], counts["failed"], counts["error"], counts["skipped"]


def _stop_container(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)


def run_tests(repo_dir: Path, test_path: str | None = None, timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> SandboxResult:
    """Run pytest (or one test path) inside the sandbox. Raises SandboxUnavailable if Docker is not ready;
    otherwise always returns a SandboxResult describing what happened."""
    validate_test_path(test_path)
    check_docker_available()
    started = time.monotonic()
    name = f"agentic-run-{uuid.uuid4().hex}"

    with tempfile.TemporaryDirectory() as report_dir:
        report_path = Path(report_dir) / REPORT_NAME
        command = _docker_command(repo_dir, report_path, test_path, name)
        try:
            done = subprocess.run(command, capture_output=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _stop_container(name)
            return SandboxResult("timeout", None, detail=f"The run did not finish within {timeout_seconds} seconds and was stopped",
                                 duration_seconds=time.monotonic() - started)

        elapsed = time.monotonic() - started
        output = (done.stdout + done.stderr).decode("utf-8", errors="replace")
        tail = output[-MAX_STDOUT_TAIL_CHARS:]

        def result(status: str, detail: str = "", **counts) -> SandboxResult:
            return SandboxResult(status, done.returncode, stdout_tail=tail, detail=detail, duration_seconds=elapsed, **counts)

        if done.returncode in (0, 1):  # pytest's codes for "ran" (tests may still have failed)
            parsed = _parse_junit(report_path) if report_path.exists() else None
            if parsed is None:
                return result("report_missing", "pytest ran but produced no readable report")
            tests, passed, failed, errors, skipped = parsed
            status = "completed" if (failed or errors) else "all_passed" if passed else "no_tests_found"
            return result(status, passed=passed, failed=failed, errors=errors, skipped=skipped, tests=tests)
        if done.returncode == 2:
            return result("collection_error", "pytest could not collect the tests (likely a bad import or syntax error)")
        if done.returncode == 4:
            return result("usage_error", "pytest was called incorrectly; see stdout_tail")
        if done.returncode == 5:
            return result("no_tests_found", "No tests were collected")
        if done.returncode == 137:
            return result("resource_limit", f"The run used more than {MEMORY_LIMIT} of memory and was stopped")
        return result("container_error", f"Docker exited with code {done.returncode}")