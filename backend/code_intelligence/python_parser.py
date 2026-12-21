"""Read Python source code with Tree-sitter and list its functions, classes and imports."""

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from backend.code_intelligence.models import Import, ParseResult, Symbol

PYTHON = Language(tree_sitter_python.language())
MAX_SIGNATURE_LENGTH = 200


def _text(node: Node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _make_symbol(outer: Node, definition: Node, source: bytes, path: str, kind: str, parent: str | None):
    name_node = definition.child_by_field_name("name")
    if name_node is None:  # broken code: Tree-sitter could not find a name
        return None
    body = definition.child_by_field_name("body")
    end = body.start_byte if body is not None else definition.end_byte
    signature = " ".join(source[definition.start_byte:end].decode("utf-8", errors="replace").split())
    name = _text(name_node)
    return Symbol(
        file_path=path,
        name=name,
        qualified_name=f"{parent}.{name}" if parent else name,
        kind=kind,
        parent=parent,
        start_line=outer.start_point.row + 1,
        end_line=outer.end_point.row + 1,
        signature=signature[:MAX_SIGNATURE_LENGTH],
    )


def _collect_symbols(root: Node, source: bytes, path: str) -> list[Symbol]:
    """Find functions, classes and methods. Functions defined inside other functions are skipped."""
    symbols: list[Symbol] = []
    # A stack instead of recursion, so very deeply nested code cannot crash us.
    stack: list[tuple[Node, str | None]] = [(root, None)]
    while stack:
        node, parent = stack.pop()
        for child in node.children:
            definition = child
            if child.type == "decorated_definition":
                definition = child.child_by_field_name("definition")
            if definition is not None and definition.type == "function_definition":
                symbol = _make_symbol(child, definition, source, path, "method" if parent else "function", parent)
                if symbol:
                    symbols.append(symbol)
            elif definition is not None and definition.type == "class_definition":
                symbol = _make_symbol(child, definition, source, path, "class", parent)
                body = definition.child_by_field_name("body")
                if symbol:
                    symbols.append(symbol)
                    if body is not None:
                        stack.append((body, symbol.qualified_name))
            elif child.child_count:
                stack.append((child, parent))  # e.g. definitions inside "if" or "try"
    symbols.sort(key=lambda symbol: (symbol.start_line, symbol.qualified_name))
    return symbols


def _name_and_alias(node: Node) -> tuple[str, str | None]:
    if node.type == "aliased_import":
        name, alias = node.child_by_field_name("name"), node.child_by_field_name("alias")
        return _text(name), _text(alias) if alias is not None else None
    return _text(node), None


def _collect_imports(root: Node, path: str) -> list[Import]:
    imports: list[Import] = []
    stack = [root]
    while stack:  # imports can be anywhere, even inside functions
        node = stack.pop()
        line = node.start_point.row + 1
        if node.type == "import_statement":
            for item in node.children_by_field_name("name"):
                module, alias = _name_and_alias(item)
                imports.append(Import(path, module, None, alias, line))
        elif node.type in ("import_from_statement", "future_import_statement"):
            module_node = node.child_by_field_name("module_name")
            module = _text(module_node) if module_node is not None else "__future__"
            for item in node.children_by_field_name("name"):
                name, alias = _name_and_alias(item)
                imports.append(Import(path, module, name, alias, line))
            if any(child.type == "wildcard_import" for child in node.children):
                imports.append(Import(path, module, "*", None, line))
        elif node.child_count:
            stack.extend(node.children)
    imports.sort(key=lambda item: (item.line, item.module, item.name or ""))
    return imports


def parse_python(source: bytes, path: str) -> ParseResult:
    parser = Parser(PYTHON)  # a new parser each time, because parsers are not thread-safe
    tree = parser.parse(source)
    return ParseResult(
        symbols=_collect_symbols(tree.root_node, source, path),
        imports=_collect_imports(tree.root_node, path),
        has_syntax_errors=tree.root_node.has_error,
    )
