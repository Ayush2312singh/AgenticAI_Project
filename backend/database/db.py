"""SQLite storage for repositories and their files."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from backend.code_intelligence.models import Import, Symbol
from backend.ingestion.scanner import FileInfo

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
