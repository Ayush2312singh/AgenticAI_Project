"""Simple containers describing a sandbox run."""

from dataclasses import dataclass, field


@dataclass
class TestOutcome:
    """One test's result, as pytest's own JSON report describes it."""

    __test__ = False  # tells pytest this is not a test class to collect, despite the name

    node_id: str  # e.g. "tests/test_app.py::test_login"
    outcome: str  # "passed", "failed", "error" or "skipped"
    message: str  # empty when outcome is "passed"


@dataclass
class SandboxResult:
    status: str  # see RunStatus in runner.py for the possible values and what each means
    exit_code: int | None
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    tests: list[TestOutcome] = field(default_factory=list)
    stdout_tail: str = ""  # last part of the output, for when the JSON report could not be read
    duration_seconds: float = 0.0
    detail: str = ""  # a short explanation for statuses like "timeout" or "setup_failed"
