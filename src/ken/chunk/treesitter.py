"""Extract nested symbol definitions from source with tree-sitter."""

from __future__ import annotations

import threading

import tree_sitter as ts

from ken.chunk.languages import SPECS, LangSpec, get_parser, supported
from ken.chunk.types import Definition

MAX_SIGNATURE_LINES = 4
MAX_SIGNATURE_CHARS = 400
MAX_DOC_LINES = 4
ANONYMOUS = "<anonymous>"
_FUNCTION_VALUES = frozenset({"arrow_function", "function_expression", "function", "generator_function"})
_state = threading.local()  # source bytes of the extraction running on this thread
_C_NAME_NODES = frozenset(
    {"identifier", "field_identifier", "qualified_identifier", "destructor_name", "operator_name", "operator_cast"}
)


def extract_definitions(text: str, language: str | None) -> tuple[Definition, ...] | None:
    """Top-level definitions (with nested children), or None when the language has no grammar."""
    if language is None or not supported(language):
        return None
    # Keep the source bytes alive and read node text from them by offset: `Node.text` in tree-sitter 0.26
    # points into the parse buffer, and a temporary `text.encode()` freed mid-walk caused access violations.
    source = text.encode("utf-8")
    tree = get_parser(language).parse(source)
    _state.source = source
    try:
        return tuple(_Extractor(SPECS[language], text.split("\n"), language).collect(tree.root_node))
    finally:
        _state.source = b""


def has_syntax_errors(text: str, language: str) -> bool:
    return supported(language) and get_parser(language).parse(text.encode("utf-8")).root_node.has_error


class _Extractor:
    def __init__(self, spec: LangSpec, lines: list[str], language: str) -> None:
        self.spec = spec
        self.lines = lines
        self.language = language

    def collect(self, node: ts.Node) -> list[Definition]:
        found: list[Definition] = []
        for child in node.named_children:
            definition = self.definition(child)
            if definition is not None:
                found.append(definition)
            elif child.type not in self.spec.functions:
                found.extend(self.collect(child))
        return found

    def definition(self, node: ts.Node) -> Definition | None:
        target = self._unwrap(node) if node.type in self.spec.wrappers else node
        if target is None:
            return None
        if target.type in self.spec.assignments:
            return self._assigned_function(node, target)
        kind = self._kind(target)
        if kind is None or (target.type in self.spec.need_body and target.child_by_field_name("body") is None):
            return None
        children = () if kind == "function" else tuple(self.collect(target))
        return Definition(
            name=_name(target) or ANONYMOUS,
            kind=kind,
            start_row=self._start(node),
            end_row=_end_row(node),
            signature=self._signature(target),
            doc=self._docstring(target) if self.language == "python" else "",
            children=children,
            owner=_go_receiver(target) if target.type == "method_declaration" and self.language == "go" else None,
        )

    def _start(self, node: ts.Node) -> int:
        return leading_comment_row(self.lines, node.start_point.row, self.spec.comments, self.spec.not_comments)

    def _kind(self, node: ts.Node) -> str | None:
        if node.type in self.spec.functions:
            return "function"
        if node.type in self.spec.classes:
            return "class"
        if node.type in self.spec.namespaces:
            return "namespace"
        return None

    def _unwrap(self, node: ts.Node) -> ts.Node | None:
        interesting = self.spec.functions | self.spec.classes | self.spec.namespaces | self.spec.assignments
        for child in node.named_children:
            if child.type in self.spec.wrappers:
                return self._unwrap(child)
            if child.type in interesting:
                return child
        return None

    def _assigned_function(self, outer: ts.Node, declaration: ts.Node) -> Definition | None:
        declarators = [c for c in declaration.named_children if c.type == "variable_declarator"]
        if len(declarators) != 1:
            return None
        value = declarators[0].child_by_field_name("value")
        name = declarators[0].child_by_field_name("name")
        if value is None or name is None or value.type not in _FUNCTION_VALUES:
            return None
        return Definition(
            name=_text(name),
            kind="function",
            start_row=self._start(outer),
            end_row=_end_row(outer),
            signature=self._signature(value, start_row=outer.start_point.row),
            doc="",
        )

    def _signature(self, node: ts.Node, start_row: int | None = None) -> str:
        start = node.start_point.row if start_row is None else start_row
        body = node.child_by_field_name("body")
        if body is None:
            end = min(_end_row(node), start + MAX_SIGNATURE_LINES - 1)
        else:
            row, col = body.start_point
            prefix = self.lines[row].encode("utf-8")[:col].decode("utf-8", errors="ignore")
            end = row - 1 if prefix.strip() == "" and row > start else row
        rows = self.lines[start : end + 1][:MAX_SIGNATURE_LINES]
        return "\n".join(rows).rstrip()[:MAX_SIGNATURE_CHARS]

    def _docstring(self, node: ts.Node) -> str:
        body = node.child_by_field_name("body")
        first = body.named_children[0] if body is not None and body.named_children else None
        if first is None or first.type != "expression_statement" or not first.named_children:
            return ""
        if first.named_children[0].type != "string":
            return ""
        rows = self.lines[first.start_point.row : _end_row(first) + 1]
        return "\n".join(rows[:MAX_DOC_LINES]).rstrip()


def leading_comment_row(lines: list[str], row: int, comments: tuple[str, ...], not_comments: tuple[str, ...]) -> int:
    """Move `row` up over directly adjacent comment lines (doc comments belong to the symbol below)."""
    while row > 0:
        above = lines[row - 1].strip()
        if not above or not above.startswith(comments) or above.startswith(not_comments):
            break
        row -= 1
    return row


def _name(node: ts.Node) -> str | None:
    named = node.child_by_field_name("name")
    if named is not None:
        return _text(named)
    if node.type == "function_definition":  # C / C++: walk the declarator chain
        declarator = node.child_by_field_name("declarator")
        while declarator is not None and declarator.type not in _C_NAME_NODES:
            declarator = declarator.child_by_field_name("declarator")
        return _text(declarator) if declarator is not None else None
    if node.type == "impl_item":  # Rust
        target = node.child_by_field_name("type")
        trait = node.child_by_field_name("trait")
        if target is None:
            return None
        return f"{_text(trait)} for {_text(target)}" if trait is not None else _text(target)
    if node.type == "type_declaration":  # Go: type Foo struct{...}
        spec = next((c for c in node.named_children if c.type in ("type_spec", "type_alias")), None)
        return _name(spec) if spec is not None else None
    return None


def _go_receiver(node: ts.Node) -> str | None:
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return None
    for param in receiver.named_children:
        kind = param.child_by_field_name("type")
        if kind is not None:
            return _text(kind).lstrip("*").split("[", 1)[0].strip() or None
    return None


def _end_row(node: ts.Node) -> int:
    row, col = node.end_point
    return row - 1 if col == 0 and row > node.start_point.row else row


def _text(node: ts.Node) -> str:
    source: bytes = getattr(_state, "source", b"")
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
