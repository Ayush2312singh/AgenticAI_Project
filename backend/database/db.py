"""SQLite storage for repositories and their files."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from backend.code_intelligence.models import Chunk, Import, Symbol
from backend.ingestion.scanner import FileInfo
from backend.retrieval.keyword_search import build_match_query, expand_identifiers

SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    files_extracted INTEGER NOT NULL,
    files_skipped INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    language TEXT NOT NULL,
    size_bytes INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_files_repo ON files(repo_id);
CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    parent TEXT,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_repo ON symbols(repo_id);
CREATE TABLE IF NOT EXISTS imports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    module TEXT NOT NULL,
    name TEXT,
    alias TEXT,
    line INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_imports_repo ON imports(repo_id);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_repo ON chunks(repo_id);
CREATE TABLE IF NOT EXISTS embedding_jobs (
    repo_id TEXT PRIMARY KEY REFERENCES repositories(id) ON DELETE CASCADE,
    status TEXT NOT NULL,  -- pending, running, done or failed
    model TEXT,
    chunks_total INTEGER NOT NULL,
    chunks_done INTEGER NOT NULL,
    error TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    tool TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    evidence_level TEXT NOT NULL,
    file_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    message TEXT NOT NULL,
    snippet TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_repo ON findings(repo_id);
CREATE TABLE IF NOT EXISTS test_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    exit_code INTEGER,
    passed INTEGER NOT NULL,
    failed INTEGER NOT NULL,
    errors INTEGER NOT NULL,
    skipped INTEGER NOT NULL,
    detail TEXT NOT NULL,
    stdout_tail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS test_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES test_runs(id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_test_outcomes_run ON test_outcomes(run_id);
CREATE TABLE IF NOT EXISTS finding_confirmations (
    finding_id INTEGER PRIMARY KEY REFERENCES findings(id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL REFERENCES test_runs(id) ON DELETE CASCADE
);
-- Full-text search. Its rowid is the id of the matching row in "chunks".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    name, path, content, parts, tokenize = 'porter unicode61'
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database, creating the file and tables if they do not exist yet."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection


def save_repository(
    db_path: Path,
    repo_id: str,
    source_type: str,
    source_name: str,
    files_skipped: int,
    files: list[FileInfo],
    symbols: list[Symbol] = (),
    imports: list[Import] = (),
    chunks: list[Chunk] = (),
) -> None:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect(db_path)) as connection, connection:  # "with connection" saves or rolls back
        connection.execute(
            "INSERT INTO repositories VALUES (?, ?, ?, ?, ?, ?)",
            (repo_id, source_type, source_name, created_at, len(files), files_skipped),
        )
        connection.executemany(
            "INSERT INTO files (repo_id, path, language, size_bytes) VALUES (?, ?, ?, ?)",
            [(repo_id, file.path, file.language, file.size_bytes) for file in files],
        )
        connection.executemany(
            "INSERT INTO symbols (repo_id, file_path, name, qualified_name, kind, parent, "
            "start_line, end_line, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (repo_id, x.file_path, x.name, x.qualified_name, x.kind, x.parent,
                 x.start_line, x.end_line, x.signature)
                for x in symbols
            ],
        )
        connection.executemany(
            "INSERT INTO imports (repo_id, file_path, module, name, alias, line) VALUES (?, ?, ?, ?, ?, ?)",
            [(repo_id, x.file_path, x.module, x.name, x.alias, x.line) for x in imports],
        )
        for chunk in chunks:
            cursor = connection.execute(
                "INSERT INTO chunks (repo_id, file_path, language, kind, name, start_line, end_line, content) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (repo_id, chunk.file_path, chunk.language, chunk.kind, chunk.name,
                 chunk.start_line, chunk.end_line, chunk.content),
            )
            connection.execute(
                "INSERT INTO chunks_fts (rowid, name, path, content, parts) VALUES (?, ?, ?, ?, ?)",
                (
                    cursor.lastrowid,
                    chunk.name or "",
                    chunk.file_path,
                    chunk.content,
                    expand_identifiers(f"{chunk.name or ''} {chunk.file_path} {chunk.content}"),
                ),
            )


def list_repositories(db_path: Path) -> list[dict]:
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT id AS repo_id, source_type, source_name, created_at, files_extracted, files_skipped "
            "FROM repositories ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_repository(db_path: Path, repo_id: str) -> dict | None:
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT id AS repo_id, source_type, source_name, created_at, files_extracted, files_skipped "
            "FROM repositories WHERE id = ?",
            (repo_id,),
        ).fetchone()
        if row is None:
            return None
        languages = connection.execute(
            "SELECT language, COUNT(*) AS files, SUM(size_bytes) AS size_bytes "
            "FROM files WHERE repo_id = ? GROUP BY language ORDER BY files DESC, language",
            (repo_id,),
        ).fetchall()
    return {**dict(row), "languages": [dict(language) for language in languages]}


def list_files(db_path: Path, repo_id: str, language: str | None = None) -> list[dict]:
    query = "SELECT path, language, size_bytes FROM files WHERE repo_id = ?"
    parameters: list = [repo_id]
    if language:
        query += " AND language = ?"
        parameters.append(language)
    with closing(connect(db_path)) as connection:
        rows = connection.execute(query + " ORDER BY path", parameters).fetchall()
    return [dict(row) for row in rows]


def list_symbols(
    db_path: Path,
    repo_id: str,
    kind: str | None = None,
    file: str | None = None,
    name: str | None = None,
    limit: int = 500,
) -> list[dict]:
    query = (
        "SELECT file_path, name, qualified_name, kind, parent, start_line, end_line, signature "
        "FROM symbols WHERE repo_id = ?"
    )
    parameters: list = [repo_id]
    if kind:
        query += " AND kind = ?"
        parameters.append(kind)
    if file:
        query += " AND file_path = ?"
        parameters.append(file)
    if name:  # instr() finds the text anywhere in the name, ignoring capital letters
        query += " AND instr(lower(qualified_name), lower(?)) > 0"
        parameters.append(name)
    query += " ORDER BY file_path, start_line, qualified_name LIMIT ?"
    parameters.append(limit)
    with closing(connect(db_path)) as connection:
        return [dict(row) for row in connection.execute(query, parameters).fetchall()]


def list_imports(db_path: Path, repo_id: str, file: str | None = None, limit: int = 500) -> list[dict]:
    query = "SELECT file_path, module, name, alias, line FROM imports WHERE repo_id = ?"
    parameters: list = [repo_id]
    if file:
        query += " AND file_path = ?"
        parameters.append(file)
    query += " ORDER BY file_path, line, module, name LIMIT ?"
    parameters.append(limit)
    with closing(connect(db_path)) as connection:
        return [dict(row) for row in connection.execute(query, parameters).fetchall()]


def count_chunks(db_path: Path, repo_id: str) -> int:
    with closing(connect(db_path)) as connection:
        return connection.execute("SELECT COUNT(*) FROM chunks WHERE repo_id = ?", (repo_id,)).fetchone()[0]


def search_chunks(db_path: Path, repo_id: str, question: str, limit: int = 10) -> list[dict]:
    """Keyword search over the chunks of one repository, best matches first."""
    match = build_match_query(question)
    if match is None:
        return []
    weights = "5.0, 3.0, 1.0, 2.0"  # name, path, content, name parts (higher = matters more)
    query = (
        "SELECT c.id AS chunk_id, c.file_path, c.language, c.kind, c.name, c.start_line, c.end_line, "
        f"c.content, -bm25(chunks_fts, {weights}) AS score "
        "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ? AND c.repo_id = ? "
        f"ORDER BY bm25(chunks_fts, {weights}) LIMIT ?"
    )
    with closing(connect(db_path)) as connection:
        rows = connection.execute(query, (match, repo_id, limit)).fetchall()
    return [{**dict(row), "score": round(row["score"], 3)} for row in rows]


def set_embedding_status(
    db_path: Path,
    repo_id: str,
    status: str,
    *,
    model: str | None = None,
    total: int | None = None,
    done: int | None = None,
    error: str | None = None,
) -> None:
    """Record how far embedding has got. Values you leave out keep their previous value."""
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect(db_path)) as connection, connection:
        old = connection.execute("SELECT * FROM embedding_jobs WHERE repo_id = ?", (repo_id,)).fetchone()
        connection.execute(
            "INSERT OR REPLACE INTO embedding_jobs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                repo_id,
                status,
                model if model is not None else (old["model"] if old else None),
                total if total is not None else (old["chunks_total"] if old else 0),
                done if done is not None else (old["chunks_done"] if old else 0),
                error,
                updated_at,
            ),
        )


def get_embedding_status(db_path: Path, repo_id: str) -> dict | None:
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT status, model, chunks_total, chunks_done, error, updated_at FROM embedding_jobs WHERE repo_id = ?",
            (repo_id,),
        ).fetchone()
    return dict(row) if row else None


def list_chunks_after(db_path: Path, repo_id: str, after_id: int, limit: int) -> list[dict]:
    """The next chunks of a repository after the given chunk id, in id order."""
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT id AS chunk_id, file_path, kind, name, content FROM chunks "
            "WHERE repo_id = ? AND id > ? ORDER BY id LIMIT ?",
            (repo_id, after_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def get_chunks_by_ids(db_path: Path, repo_id: str, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    placeholders = ", ".join("?" for _ in ids)
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT id AS chunk_id, file_path, language, kind, name, start_line, end_line, content "
            f"FROM chunks WHERE repo_id = ? AND id IN ({placeholders})",
            [repo_id, *ids],
        ).fetchall()
    return {row["chunk_id"]: dict(row) for row in rows}


SEVERITY_SORT = "CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END"


def replace_findings(db_path: Path, repo_id: str, tool: str, findings: list) -> None:
    """Save the findings of one tool, replacing that tool's earlier findings for this repository."""
    with closing(connect(db_path)) as connection, connection:
        connection.execute("DELETE FROM findings WHERE repo_id = ? AND tool = ?", (repo_id, tool))
        connection.executemany(
            "INSERT INTO findings (repo_id, tool, rule_id, severity, category, evidence_level, file_path, "
            "start_line, end_line, message, snippet) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (repo_id, f.tool, f.rule_id, f.severity, f.category, f.evidence_level, f.file_path,
                 f.start_line, f.end_line, f.message, f.snippet)
                for f in findings
            ],
        )


def list_findings(
    db_path: Path,
    repo_id: str,
    severity: str | None = None,
    category: str | None = None,
    rule: str | None = None,
    file: str | None = None,
    tool: str | None = None,
    limit: int = 100,
) -> list[dict]:
    query = (
        "SELECT id AS finding_id, tool, rule_id, severity, category, evidence_level, file_path, start_line, "
        "end_line, message, snippet FROM findings WHERE repo_id = ?"
    )
    parameters: list = [repo_id]
    for column, value in (("severity", severity), ("category", category), ("rule_id", rule), ("file_path", file), ("tool", tool)):
        if value:
            query += f" AND {column} = ?"  # the column names above are fixed by us; values are parameters
            parameters.append(value)
    query += f" ORDER BY {SEVERITY_SORT}, file_path, start_line LIMIT ?"
    parameters.append(limit)
    with closing(connect(db_path)) as connection:
        return [dict(row) for row in connection.execute(query, parameters).fetchall()]


def findings_summary(db_path: Path, repo_id: str) -> dict:
    with closing(connect(db_path)) as connection:
        by_severity = {
            row["severity"]: row["n"]
            for row in connection.execute(
                f"SELECT severity, COUNT(*) AS n FROM findings WHERE repo_id = ? GROUP BY severity ORDER BY {SEVERITY_SORT}",
                (repo_id,),
            )
        }
        by_rule = [
            dict(row)
            for row in connection.execute(
                "SELECT rule_id, severity, COUNT(*) AS count FROM findings WHERE repo_id = ? "
                f"GROUP BY rule_id, severity ORDER BY count DESC, {SEVERITY_SORT}, rule_id LIMIT 10",
                (repo_id,),
            )
        ]
    return {"total": sum(by_severity.values()), "by_severity": by_severity, "top_rules": by_rule}


def save_test_run(db_path: Path, repo_id: str, result) -> int:
    """Save a sandbox test run (a SandboxResult). Returns the new run's id."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect(db_path)) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO test_runs (repo_id, status, exit_code, passed, failed, errors, skipped, detail, "
            "stdout_tail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (repo_id, result.status, result.exit_code, result.passed, result.failed, result.errors,
             result.skipped, result.detail, result.stdout_tail, created_at),
        )
        run_id = cursor.lastrowid
        connection.executemany(
            "INSERT INTO test_outcomes (run_id, node_id, outcome, message) VALUES (?, ?, ?, ?)",
            [(run_id, t.node_id, t.outcome, t.message) for t in result.tests],
        )
    return run_id


def get_test_run(db_path: Path, repo_id: str, run_id: int) -> dict | None:
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT id AS run_id, status, exit_code, passed, failed, errors, skipped, detail, stdout_tail, created_at "
            "FROM test_runs WHERE id = ? AND repo_id = ?",
            (run_id, repo_id),
        ).fetchone()
        if row is None:
            return None
        outcomes = connection.execute(
            "SELECT node_id, outcome, message FROM test_outcomes WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
    return {**dict(row), "tests": [dict(o) for o in outcomes]}


def list_test_runs(db_path: Path, repo_id: str, limit: int = 20) -> list[dict]:
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT id AS run_id, status, exit_code, passed, failed, errors, skipped, created_at "
            "FROM test_runs WHERE repo_id = ? ORDER BY id DESC LIMIT ?",
            (repo_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def mark_finding_confirmed(db_path: Path, repo_id: str, finding_id: int, run_id: int, confirmed: bool) -> bool:
    """Record that a test run confirmed (the bug is real) or refuted (the tests passed anyway)
    one specific finding. Returns False if the finding does not belong to this repository."""
    with closing(connect(db_path)) as connection, connection:
        row = connection.execute("SELECT id FROM findings WHERE id = ? AND repo_id = ?", (finding_id, repo_id)).fetchone()
        if row is None:
            return False
        connection.execute(
            "UPDATE findings SET evidence_level = ? WHERE id = ?",
            ("confirmed" if confirmed else "refuted", finding_id),
        )
        connection.execute(
            "INSERT OR REPLACE INTO finding_confirmations (finding_id, run_id) VALUES (?, ?)", (finding_id, run_id)
        )
    return True


def get_finding(db_path: Path, repo_id: str, finding_id: int) -> dict | None:
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT id AS finding_id, tool, rule_id, severity, category, evidence_level, file_path, "
            "start_line, end_line, message, snippet FROM findings WHERE id = ? AND repo_id = ?",
            (finding_id, repo_id),
        ).fetchone()
    return dict(row) if row else None
