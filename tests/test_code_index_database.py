import pytest

from backend.code_intelligence.models import Import, Symbol
from backend.database import db
from backend.ingestion.scanner import FileInfo


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    symbols = [
        Symbol("a.py", "User", "User", "class", None, 1, 9, "class User:"),
        Symbol("a.py", "save", "User.save", "method", "User", 2, 4, "def save(self):"),
        Symbol("b.py", "login", "login", "function", None, 1, 3, "def login(user):"),
    ]
    imports = [Import("a.py", "os", None, None, 1), Import("b.py", "a", "User", None, 1)]
    files = [FileInfo("a.py", "Python", 10), FileInfo("b.py", "Python", 20)]
    db.save_repository(path, "r1", "zip", "x.zip", 0, files, symbols, imports)
    return path


def test_list_symbols_and_filters(db_path):
    assert [s["qualified_name"] for s in db.list_symbols(db_path, "r1")] == ["User", "User.save", "login"]
    assert [s["name"] for s in db.list_symbols(db_path, "r1", kind="method")] == ["save"]
    assert [s["name"] for s in db.list_symbols(db_path, "r1", file="b.py")] == ["login"]
    assert [s["name"] for s in db.list_symbols(db_path, "r1", name="SAVE")] == ["save"]
    assert len(db.list_symbols(db_path, "r1", limit=2)) == 2


def test_list_imports_and_filter(db_path):
    assert len(db.list_imports(db_path, "r1")) == 2
    assert [i["module"] for i in db.list_imports(db_path, "r1", file="b.py")] == ["a"]


def test_other_repositories_are_not_mixed_in(db_path):
    assert db.list_symbols(db_path, "other") == []
    assert db.list_imports(db_path, "other") == []


def test_search_text_is_not_treated_as_sql(db_path):
    assert db.list_symbols(db_path, "r1", name="x' OR '1'='1") == []
