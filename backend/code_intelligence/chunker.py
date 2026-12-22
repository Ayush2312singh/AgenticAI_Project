"""Cut files into chunks that follow the structure of the code."""

from backend.code_intelligence.models import Chunk, Symbol

MAX_CHARS = 3000  # about 750 tokens
TEXT_WINDOW_LINES = 60
TEXT_OVERLAP_LINES = 10


def _split_by_size(lines: list[str], first_line: int) -> list[tuple[int, int, str]]:
    """Group whole lines into pieces of at most MAX_CHARS. Returns (start, end, text)."""
    pieces: list[tuple[int, str]] = []
    for offset, line in enumerate(lines):
        number = first_line + offset
        if len(line) <= MAX_CHARS:
            pieces.append((number, line))
        else:  # e.g. minified code on a single huge line
            pieces.extend((number, line[i:i + MAX_CHARS]) for i in range(0, len(line), MAX_CHARS))

    groups: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    size = 0
    for number, text in pieces:
        if current and size + len(text) + 1 > MAX_CHARS:
            groups.append(current)
            current, size = [], 0
        current.append((number, text))
        size += len(text) + 1
    if current:
        groups.append(current)
    return [(group[0][0], group[-1][0], "\n".join(text for _, text in group)) for group in groups]


def _emit(chunks, path, language, kind, name, lines, first_line):
    """Add chunks for lines[...], without blank lines at the edges. Blank-only input adds nothing."""
    while lines and not lines[0].strip():
        lines, first_line = lines[1:], first_line + 1
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if not lines:
        return
    for start, end, text in _split_by_size(lines, first_line):
        chunks.append(Chunk(path, language, kind, name, start, end, text))


def chunk_by_symbols(path: str, language: str, text: str, symbols: list[Symbol]) -> list[Chunk]:
    """Chunk a code file: one chunk per function or method, one per class header,
    and "code" chunks for everything else (imports, constants, scripts)."""
    lines = text.splitlines()
    covered = [False] * (len(lines) + 2)  # covered[n] is True when line n belongs to a symbol chunk
    chunks: list[Chunk] = []

    for symbol in symbols:
        start, end = symbol.start_line, min(symbol.end_line, len(lines))
        if symbol.kind == "class":
            # A class chunk stops where its first member starts; members get their own chunks.
            member_starts = [
                other.start_line
                for other in symbols
                if other.qualified_name.startswith(symbol.qualified_name + ".") and other.start_line > start
            ]
            if member_starts:
                end = max(start, min(member_starts) - 1)
        if start > end:
            continue
        for number in range(start, end + 1):
            covered[number] = True
        _emit(chunks, path, language, symbol.kind, symbol.qualified_name, lines[start - 1:end], start)

    run_start = None
    for number in range(1, len(lines) + 2):
        if number <= len(lines) and not covered[number]:
            run_start = run_start or number
        elif run_start:
            _emit(chunks, path, language, "code", None, lines[run_start - 1:number - 1], run_start)
            run_start = None

    chunks.sort(key=lambda chunk: (chunk.start_line, chunk.end_line))
    return chunks


def chunk_text(path: str, language: str, text: str) -> list[Chunk]:
    """Chunk files we cannot parse yet (Markdown, JSON, JavaScript...) in overlapping line windows."""
    lines = text.splitlines()
    chunks: list[Chunk] = []
    start = 0
    while start < len(lines):
        end = min(start + TEXT_WINDOW_LINES, len(lines))
        _emit(chunks, path, language, "text", None, lines[start:end], start + 1)
        if end == len(lines):
            break
        start = end - TEXT_OVERLAP_LINES
    return chunks
