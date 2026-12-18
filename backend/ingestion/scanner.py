"""Look inside an extracted repository: find its real root and detect languages."""

import os
from dataclasses import dataclass
from pathlib import Path

LANGUAGES_BY_EXTENSION = {
    ".py": "Python",
    ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".java": "Java",
    ".c": "C", ".h": "C/C++ Header",
    ".cpp": "C++", ".cc": "C++", ".cxx": "C++", ".hpp": "C++",
    ".cs": "C#", ".go": "Go", ".rs": "Rust", ".rb": "Ruby", ".php": "PHP",
    ".kt": "Kotlin", ".swift": "Swift",
    ".html": "HTML", ".css": "CSS", ".sql": "SQL",
    ".sh": "Shell", ".ps1": "PowerShell",
    ".md": "Markdown", ".txt": "Text",
    ".json": "JSON", ".yml": "YAML", ".yaml": "YAML", ".toml": "TOML", ".xml": "XML",
    ".ipynb": "Jupyter Notebook",
}
LANGUAGES_BY_FILENAME = {"dockerfile": "Dockerfile", "makefile": "Makefile"}


@dataclass
class FileInfo:
    path: str  # relative to the repository root, using "/"
    language: str
    size_bytes: int


def detect_language(path: str) -> str:
    """Guess a file's language from its name. Unknown files are called "Other"."""
    name = path.rsplit("/", 1)[-1].lower()
    if name in LANGUAGES_BY_FILENAME:
        return LANGUAGES_BY_FILENAME[name]
    return LANGUAGES_BY_EXTENSION.get(Path(name).suffix, "Other")


def find_repo_root(repo_dir: Path) -> Path:
    """GitHub and most ZIP tools wrap everything in one folder; step inside it."""
    entries = list(repo_dir.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return repo_dir


def scan_repository(repo_dir: Path) -> list[FileInfo]:
    root = find_repo_root(repo_dir)
    files = []
    for folder, _, names in os.walk(root):
        for name in names:
            full_path = Path(folder) / name
            relative = full_path.relative_to(root).as_posix()
            files.append(FileInfo(relative, detect_language(relative), full_path.stat().st_size))
    return sorted(files, key=lambda file: file.path)
