"""Simple containers for what we learn about the code."""

from dataclasses import dataclass, field


@dataclass
class Symbol:
    file_path: str
    name: str  # "login"
    qualified_name: str  # "AuthService.login"
    kind: str  # "function", "method" or "class"
    parent: str | None  # the class that contains it, if any
    start_line: int  # first line (including decorators), starting at 1
    end_line: int
    signature: str  # e.g. "def login(self, user) -> bool:"


@dataclass
class Import:
    file_path: str
    module: str  # "os.path", or ".models" for a relative import
    name: str | None  # "join" in "from os.path import join"; None for "import os"
    alias: str | None  # "np" in "import numpy as np"
    line: int


@dataclass
class ParseResult:
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    has_syntax_errors: bool = False


@dataclass
class Chunk:
    """A piece of a file that can be searched and shown on its own."""

    file_path: str
    language: str
    kind: str  # "function", "method", "class", "code" (imports, constants...) or "text"
    name: str | None  # qualified name for functions, methods and classes
    start_line: int
    end_line: int
    content: str
