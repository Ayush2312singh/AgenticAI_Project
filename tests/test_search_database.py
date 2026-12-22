import pytest

from backend.code_intelligence.models import Chunk
from backend.database import db


def chunk(path, kind, name, content, start=1, end=5, language="Python"):
    return Chunk(path, language, kind, name, start, end, content)


CHUNKS = [
    chunk("auth/service.py", "class", "AuthService", "class AuthService:\n    pass"),
    chunk("auth/service.py", "method", "AuthService.login", "def login(self, user):\n    return check_password(user)"),
    chunk("db/connection.py", "function", "connect_database", "def connect_database(url):\n    return create_engine(url)"),
    chunk("docs/README.md", "text", None, "This project explains authentication and the database.", language="Markdown"),
]


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    db.save_repository(path, "r1", "zip", "x.zip", 0, [], chunks=CHUNKS)
    db.save_repository(path, "r2", "zip", "y.zip", 0, [], chunks=[chunk("other.py", "function", "login", "def login(): pass")])
    return path


def paths(results):
    return [(r["file_path"], r["name"]) for r in results]


def test_search_finds_by_name_and_ranks_names_first(db_path):
    results = db.search_chunks(db_path, "r1", "login")
    assert paths(results) == [("auth/service.py", "AuthService.login")]
    assert results[0]["start_line"] == 1 and results[0]["end_line"] == 5
    assert results[0]["score"] > 0


def test_camel_case_part_finds_the_class(db_path):
    assert ("auth/service.py", "AuthService") in paths(db.search_chunks(db_path, "r1", "auth service"))


def test_snake_case_part_finds_function(db_path):
    assert paths(db.search_chunks(db_path, "r1", "database connect")[:1]) == [("db/connection.py", "connect_database")]


def test_stemming_matches_word_forms(db_path):
    found = paths(db.search_chunks(db_path, "r1", "authenticate"))
    assert ("docs/README.md", None) in found  # "authentication" in the README


def test_search_is_limited_to_one_repository(db_path):
    assert paths(db.search_chunks(db_path, "r2", "login")) == [("other.py", "login")]
    assert db.search_chunks(db_path, "nope", "login") == []


def test_limit_and_empty_questions(db_path):
    assert len(db.search_chunks(db_path, "r1", "auth database login", limit=2)) == 2
    assert db.search_chunks(db_path, "r1", "the a is") == []
    assert db.count_chunks(db_path, "r1") == 4


@pytest.mark.parametrize("attack", ['" OR 1=1 --', "NEAR(a b)", "foo*", "x:y", "'; DROP TABLE chunks; --"])
def test_odd_input_never_crashes_or_leaks(db_path, attack):
    db.search_chunks(db_path, "r1", attack)
    assert db.count_chunks(db_path, "r1") == 4
