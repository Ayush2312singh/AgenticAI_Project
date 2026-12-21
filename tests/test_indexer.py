from backend.code_intelligence.indexer import index_repository
from backend.ingestion.scanner import scan_repository


def write(folder, files):
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def test_indexes_only_supported_languages(tmp_path):
    write(
        tmp_path,
        {
            "app/main.py": "import os\n\ndef run():\n    pass\n",
            "app/models.py": "class User:\n    def save(self):\n        pass\n",
            "web/index.js": "function hello() {}\n",
            "README.md": "# Title\n",
        },
    )
    index = index_repository(tmp_path, scan_repository(tmp_path))
    assert index.files_parsed == 2
    assert index.files_failed == 0
    assert index.files_with_syntax_errors == 0
    assert sorted((s.file_path, s.qualified_name) for s in index.symbols) == [
        ("app/main.py", "run"),
        ("app/models.py", "User"),
        ("app/models.py", "User.save"),
    ]
    assert [(i.file_path, i.module) for i in index.imports] == [("app/main.py", "os")]


def test_counts_syntax_errors_and_unreadable_files(tmp_path):
    write(tmp_path, {"good.py": "def ok():\n    pass\n", "bad.py": "def broken(:\n"})
    files = scan_repository(tmp_path)
    (tmp_path / "good.py").unlink()  # now the scanner's list points at a missing file
    index = index_repository(tmp_path, files)
    assert index.files_failed == 1
    assert index.files_parsed == 1
    assert index.files_with_syntax_errors == 1
