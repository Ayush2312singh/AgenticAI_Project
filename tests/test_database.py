import pytest

from backend.database import db
from backend.ingestion.scanner import FileInfo


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


FILES = [FileInfo("a.py", "Python", 10), FileInfo("b.py", "Python", 20), FileInfo("c.md", "Markdown", 5)]


def test_save_and_read_repository(db_path):
    db.save_repository(db_path, "r1", "zip", "my.zip", 2, FILES)
    repository = db.get_repository(db_path, "r1")
    assert repository["source_name"] == "my.zip"
    assert repository["files_extracted"] == 3
    assert repository["files_skipped"] == 2
    assert repository["languages"] == [
        {"language": "Python", "files": 2, "size_bytes": 30},
        {"language": "Markdown", "files": 1, "size_bytes": 5},
    ]


def test_missing_repository_returns_none(db_path):
    assert db.get_repository(db_path, "nope") is None


def test_list_repositories_newest_first(db_path):
    db.save_repository(db_path, "r1", "zip", "first.zip", 0, FILES)
    db.save_repository(db_path, "r2", "github", "octocat/Hello-World", 0, [])
    assert [repo["repo_id"] for repo in db.list_repositories(db_path)] == ["r2", "r1"]


def test_list_files_with_language_filter(db_path):
    db.save_repository(db_path, "r1", "zip", "my.zip", 0, FILES)
    assert [file["path"] for file in db.list_files(db_path, "r1")] == ["a.py", "b.py", "c.md"]
    assert [file["path"] for file in db.list_files(db_path, "r1", "Markdown")] == ["c.md"]


def test_sql_injection_text_is_treated_as_plain_text(db_path):
    db.save_repository(db_path, "r1", "zip", "my.zip", 0, FILES)
    assert db.list_files(db_path, "r1", "Python' OR '1'='1") == []
    assert db.get_repository(db_path, "r1' OR '1'='1") is None
    assert len(db.list_repositories(db_path)) == 1
