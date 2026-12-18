import pytest

from backend.ingestion.scanner import detect_language, find_repo_root, scan_repository


@pytest.mark.parametrize(
    "path, expected",
    [
        ("app/main.py", "Python"),
        ("UPPER.PY", "Python"),
        ("web/App.tsx", "TypeScript"),
        ("web/app.js", "JavaScript"),
        ("src/Main.java", "Java"),
        ("src/engine.cpp", "C++"),
        ("deploy/Dockerfile", "Dockerfile"),
        ("README", "Other"),
        (".gitignore", "Other"),
        ("data/archive.tar.gz", "Other"),
    ],
)
def test_detect_language(path, expected):
    assert detect_language(path) == expected


def make_files(folder, names):
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1")


def test_scan_steps_into_single_wrapper_folder(tmp_path):
    make_files(tmp_path / "repo-abc123", ["main.py", "pkg/util.py", "README.md"])
    files = scan_repository(tmp_path)
    assert [file.path for file in files] == ["README.md", "main.py", "pkg/util.py"]
    assert [file.language for file in files] == ["Markdown", "Python", "Python"]
    assert files[0].size_bytes == 5


def test_scan_keeps_paths_when_there_is_no_wrapper(tmp_path):
    make_files(tmp_path, ["main.py", "src/app.js"])
    assert find_repo_root(tmp_path) == tmp_path
    assert [file.path for file in scan_repository(tmp_path)] == ["main.py", "src/app.js"]


def test_scan_empty_folder(tmp_path):
    assert scan_repository(tmp_path) == []
