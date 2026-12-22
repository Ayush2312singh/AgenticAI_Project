"""Parse and chunk every supported file in a repository."""

from dataclasses import dataclass, field
from pathlib import Path

from backend.code_intelligence.chunker import chunk_by_symbols, chunk_text
from backend.code_intelligence.models import Chunk, Import, Symbol
from backend.code_intelligence.python_parser import parse_python
from backend.ingestion.scanner import FileInfo

# Language name -> parser. JavaScript, TypeScript, Java and C++ will be added here later.
PARSERS = {"Python": parse_python}

SKIPPED_LANGUAGES = {"Other", "Jupyter Notebook"}  # unknown or noisy files are not chunked
MAX_UNPARSED_FILE_BYTES = 200_000  # big JSON, XML and similar files are not worth searching


@dataclass
class CodeIndex:
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    files_parsed: int = 0
    files_with_syntax_errors: int = 0
    files_failed: int = 0


def index_repository(root: Path, files: list[FileInfo]) -> CodeIndex:
    index = CodeIndex()
    for file in files:
        parse = PARSERS.get(file.language)
        if file.language in SKIPPED_LANGUAGES or (parse is None and file.size_bytes > MAX_UNPARSED_FILE_BYTES):
            continue
        try:
            data = (root / file.path).read_bytes()
        except Exception:  # one unreadable file must not stop the whole repository
            index.files_failed += 1
            continue
        if b"\x00" in data[:1024]:  # binary file
            continue

        symbols: list[Symbol] = []
        if parse is not None:
            try:
                result = parse(data, file.path)
            except Exception:
                index.files_failed += 1
            else:
                index.files_parsed += 1
                index.files_with_syntax_errors += result.has_syntax_errors
                symbols = result.symbols
                index.symbols.extend(result.symbols)
                index.imports.extend(result.imports)

        text = data.decode("utf-8", errors="replace")
        if parse is not None:
            index.chunks.extend(chunk_by_symbols(file.path, file.language, text, symbols))
        else:
            index.chunks.extend(chunk_text(file.path, file.language, text))
    return index
