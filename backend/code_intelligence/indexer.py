"""Parse every supported file in a repository."""

from dataclasses import dataclass, field
from pathlib import Path

from backend.code_intelligence.models import Import, Symbol
from backend.code_intelligence.python_parser import parse_python
from backend.ingestion.scanner import FileInfo

# Language name -> parser. JavaScript, TypeScript, Java and C++ will be added here later.
PARSERS = {"Python": parse_python}


@dataclass
class CodeIndex:
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    files_parsed: int = 0
    files_with_syntax_errors: int = 0
    files_failed: int = 0


def index_repository(root: Path, files: list[FileInfo]) -> CodeIndex:
    index = CodeIndex()
    for file in files:
        parse = PARSERS.get(file.language)
        if parse is None:
            continue
        try:
            result = parse((root / file.path).read_bytes(), file.path)
        except Exception:  # one unreadable file must not stop the whole repository
            index.files_failed += 1
            continue
        index.files_parsed += 1
        index.files_with_syntax_errors += result.has_syntax_errors
        index.symbols.extend(result.symbols)
        index.imports.extend(result.imports)
    return index
