from backend.code_intelligence.chunker import MAX_CHARS, chunk_by_symbols, chunk_text
from backend.code_intelligence.python_parser import parse_python

SOURCE = """import os

TIMEOUT = 30


@decorator
def helper(x):
    return x


class Service:
    \"\"\"Does things.\"\"\"

    limit = 5

    def run(self):
        return 1

    def stop(self):
        return 2


if __name__ == "__main__":
    helper(1)
"""


def chunks_for(source):
    symbols = parse_python(source.encode(), "app.py").symbols
    return chunk_by_symbols("app.py", "Python", source, symbols)


def summary(chunks):
    return [(c.kind, c.name, c.start_line, c.end_line) for c in chunks]


def test_chunks_follow_code_structure():
    assert summary(chunks_for(SOURCE)) == [
        ("code", None, 1, 3),  # imports and constants
        ("function", "helper", 6, 8),  # includes the decorator line
        ("class", "Service", 11, 14),  # header only: members have their own chunks
        ("method", "Service.run", 16, 17),
        ("method", "Service.stop", 19, 20),
        ("code", None, 23, 24),  # the script part at the bottom
    ]


def test_chunk_content_is_the_exact_source_lines():
    chunks = {c.name: c for c in chunks_for(SOURCE) if c.name}
    assert chunks["helper"].content == "@decorator\ndef helper(x):\n    return x"
    assert chunks["Service"].content.startswith("class Service:")
    assert "def run" not in chunks["Service"].content
    assert chunks["Service.run"].content == "    def run(self):\n        return 1"


def test_every_code_line_is_in_exactly_one_chunk():
    chunks = chunks_for(SOURCE)
    lines = SOURCE.splitlines()
    covered = [n for c in chunks for n in range(c.start_line, c.end_line + 1)]
    assert len(covered) == len(set(covered))
    for number, line in enumerate(lines, start=1):
        if line.strip():
            assert number in covered, f"line {number} is missing: {line!r}"


def test_class_without_methods_is_one_chunk():
    chunks = chunks_for("class Empty:\n    x = 1\n    y = 2\n")
    assert summary(chunks) == [("class", "Empty", 1, 3)]


def test_huge_function_is_split_into_pieces():
    body = "\n".join(f"    value_{i} = {i}" for i in range(600))
    chunks = chunks_for(f"def big():\n{body}\n")
    assert len(chunks) > 1
    assert all(c.name == "big" and len(c.content) <= MAX_CHARS for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 601


def test_blank_or_empty_files_make_no_chunks():
    assert chunks_for("") == []
    assert chunks_for("\n\n   \n") == []


def test_text_chunks_overlap_and_cover_the_file():
    text = "\n".join(f"line {i}" for i in range(1, 131))
    chunks = chunk_text("notes.md", "Markdown", text)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 60), (51, 110), (101, 130)]
    assert all(c.kind == "text" and c.name is None for c in chunks)


def test_one_enormous_line_is_cut_up():
    chunks = chunk_text("min.js", "JavaScript", "x" * (MAX_CHARS * 2 + 10))
    assert len(chunks) == 3
    assert all(len(c.content) <= MAX_CHARS for c in chunks)
