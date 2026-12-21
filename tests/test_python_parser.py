from backend.code_intelligence.python_parser import parse_python

SAMPLE = b'''import os, sys as s
from a.b import c, d as e
from . import x
from ..pkg import *
from __future__ import annotations

@decorator
async def fetch(a, b=1) -> int:
    """Docstring."""
    import json
    def inner():
        pass

class Service(Base):
    def run(self):
        pass

    class Settings:
        def load(self):
            pass

if True:
    def conditional():
        pass
'''


def symbol_summary(result):
    return [(s.qualified_name, s.kind, s.parent, s.start_line, s.end_line) for s in result.symbols]


def test_finds_functions_classes_and_methods():
    result = parse_python(SAMPLE, "app.py")
    assert symbol_summary(result) == [
        ("fetch", "function", None, 7, 12),  # starts on the decorator line
        ("Service", "class", None, 14, 20),
        ("Service.run", "method", "Service", 15, 16),
        ("Service.Settings", "class", "Service", 18, 20),
        ("Service.Settings.load", "method", "Service.Settings", 19, 20),
        ("conditional", "function", None, 23, 24),
    ]
    assert result.has_syntax_errors is False


def test_nested_function_is_not_listed():
    names = [s.name for s in parse_python(SAMPLE, "app.py").symbols]
    assert "inner" not in names


def test_signature_is_one_clean_line():
    source = b"def long_one(\n    a,\n    b: int = 2,\n) -> str:\n    return ''\n"
    [symbol] = parse_python(source, "x.py").symbols
    assert symbol.signature == "def long_one( a, b: int = 2, ) -> str:"
    assert symbol.file_path == "x.py"


def test_async_signature_keeps_async():
    [symbol] = parse_python(b"async def go():\n    pass\n", "x.py").symbols
    assert symbol.signature == "async def go():"


def test_finds_imports_everywhere():
    result = parse_python(SAMPLE, "app.py")
    found = [(i.module, i.name, i.alias, i.line) for i in result.imports]
    assert found == [
        ("os", None, None, 1),
        ("sys", None, "s", 1),
        ("a.b", "c", None, 2),
        ("a.b", "d", "e", 2),
        (".", "x", None, 3),
        ("..pkg", "*", None, 4),
        ("__future__", "annotations", None, 5),
        ("json", None, None, 10),  # an import inside a function
    ]


def test_syntax_errors_are_flagged_but_good_code_is_still_found():
    result = parse_python(b"def ok():\n    pass\n\ndef broken(:\n    x = \n", "bad.py")
    assert result.has_syntax_errors is True
    assert "ok" in [s.name for s in result.symbols]


def test_empty_and_strange_files_do_not_crash():
    assert parse_python(b"", "empty.py").symbols == []
    parse_python(b"\xff\xfe def x(): pass", "weird.py")  # not valid UTF-8


def test_extremely_long_expression_does_not_crash():
    source = ("x = " + " + ".join(["1"] * 20000) + "\ndef after():\n    pass\n").encode()
    assert [s.name for s in parse_python(source, "big.py").symbols] == ["after"]
