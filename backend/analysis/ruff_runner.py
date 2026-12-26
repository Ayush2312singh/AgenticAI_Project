"""Check Python code with Ruff. Ruff only reads the code. It never runs it and never changes it."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from backend.security.redaction import redact_secrets

CONFIG = Path(__file__).with_name("ruff.toml")
TIMEOUT_SECONDS = 120
MAX_FINDINGS = 2000
MAX_SNIPPET_LINES = 9
MAX_LINE_CHARS = 200
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
# Ruff gets only these environment variables, so it can never see API keys.
SAFE_ENVIRONMENT = {"SYSTEMROOT", "PATH", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LANG"}


class AnalysisError(Exception):
    """Ruff could not be run or its answer could not be understood."""


@dataclass
class Finding:
    tool: str
    rule_id: str
    severity: str  # high = likely wrong, medium = suspicious or security-sensitive, low = tidiness
    category: str  # bug-risk, security or hygiene
    evidence_level: str  # tool_warning now; later also "confirmed" (a test failed) and "hypothesis" (AI idea)
    file_path: str
    start_line: int
    end_line: int
    message: str
    snippet: str


def classify(code: str) -> tuple[str, str]:
    """Turn a Ruff rule code into (severity, category)."""
    if code == "invalid-syntax" or code.startswith(("E9", "PLE", "F5", "F7")) or code in {"F821", "F822", "F823"}:
        return "high", "bug-risk"
    if code in {"F401", "F841"}:
        return "low", "hygiene"
    if code == "S113":  # a web request without a timeout
        return "low", "security"
    if code == "B018":  # "useless expression": often a property read on purpose, like response.content
        return "low", "hygiene"
    if code.startswith("S"):
        return "medium", "security"
    if code.startswith(("F", "B")):
        return "medium", "bug-risk"
    return "low", "hygiene"


def ruff_version() -> str:
    try:
        return metadata.version("ruff")
    except metadata.PackageNotFoundError:
        return "not installed"


def _snippet(root: Path, relative: str, start: int, end: int) -> str:
    """The lines around the finding, numbered, with secrets hidden."""
    try:
        lines = (root / relative).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    first = max(1, start - 2)
    last = min(len(lines), max(end, start) + 2, first + MAX_SNIPPET_LINES - 1)
    shown = "\n".join(f"{n} | {lines[n - 1][:MAX_LINE_CHARS]}" for n in range(first, last + 1))
    return redact_secrets(shown)[0]


def run_ruff(root: Path) -> tuple[list[Finding], int]:
    """Check every Python file under root. Returns (findings, how many were found before the cap)."""
    root = root.resolve()
    command = [
        sys.executable, "-m", "ruff", "check",
        "--config", str(CONFIG),  # our settings; the repository's own settings are ignored
        "--ignore-noqa",  # "# noqa" comments in the repository cannot hide anything
        "--no-cache", "--exit-zero", "--output-format", "json",
        ".",  # no --fix: files are never changed
    ]
    environment = {k: v for k, v in os.environ.items() if k.upper() in SAFE_ENVIRONMENT}
    try:
        done = subprocess.run(command, cwd=root, env=environment, capture_output=True, timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        raise AnalysisError(f"Ruff took longer than {TIMEOUT_SECONDS} seconds and was stopped")
    except OSError as error:
        raise AnalysisError(f"Could not start Ruff: {error}")

    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", errors="replace").strip()
        if "No module named ruff" in detail:
            raise AnalysisError("Ruff is not installed. Run: python -m pip install -r requirements.txt")
        raise AnalysisError(f"Ruff failed: {detail[-300:]}")
    try:
        raw = json.loads(done.stdout.decode("utf-8", errors="replace") or "[]")
    except ValueError:
        raise AnalysisError("Ruff gave an answer we could not read")

    findings: list[Finding] = []
    seen: set[tuple] = set()
    for item in raw:
        try:
            relative = Path(item["filename"]).resolve().relative_to(root).as_posix()
        except ValueError:  # a path outside the repository: ignore it
            continue
        code = item.get("code") or "invalid-syntax"
        start = item["location"]["row"]
        end = item["end_location"]["row"]
        if code == "invalid-syntax" and ("syntax", relative, start) in seen:
            continue  # one broken line often gives several messages; keep the first
        seen.add(("syntax", relative, start) if code == "invalid-syntax" else (code, relative, start, item["message"]))
        severity, category = classify(code)
        findings.append(Finding("ruff", code, severity, category, "tool_warning", relative, start, end,
                                item["message"], ""))
    findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.file_path, f.start_line, f.rule_id))
    total = len(findings)
    findings = findings[:MAX_FINDINGS]
    for finding in findings:
        finding.snippet = _snippet(root, finding.file_path, finding.start_line, finding.end_line)
    return findings, total
