"""Per-language tree-sitter node specs. Grammars are bundled wheels (no runtime downloads)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from functools import cache

import tree_sitter as ts


@dataclass(frozen=True)
class LangSpec:
    module: str
    language_fn: str
    functions: frozenset[str]
    classes: frozenset[str]  # containers whose function children are methods
    namespaces: frozenset[str] = frozenset()  # containers whose function children stay functions
    wrappers: frozenset[str] = frozenset()  # decorators / export / template: range of the wrapper wins
    assignments: frozenset[str] = frozenset()  # `const f = () => ...` style function definitions
    need_body: frozenset[str] = frozenset()  # container types that only count with a body (C structs)
    comments: tuple[str, ...] = ("//", "/*", "*", "*/")  # leading comment lines attach to the symbol below
    not_comments: tuple[str, ...] = ()  # lines that look like comments but are code (#include, #!)
    extra: dict[str, str] = field(default_factory=dict)


_HASH_COMMENTS = ("#",)
_PREPROCESSOR = ("#include", "#define", "#if", "#endif", "#else", "#elif", "#pragma", "#undef", "#import")


_JS_FUNCS = frozenset({"function_declaration", "generator_function_declaration", "method_definition"})
_JS_ASSIGN = frozenset({"lexical_declaration", "variable_declaration"})
_TS_CLASSES = frozenset(
    {"class_declaration", "abstract_class_declaration", "interface_declaration", "enum_declaration"}
)

SPECS: dict[str, LangSpec] = {
    "python": LangSpec(
        "tree_sitter_python",
        "language",
        functions=frozenset({"function_definition"}),
        classes=frozenset({"class_definition"}),
        wrappers=frozenset({"decorated_definition"}),
        comments=_HASH_COMMENTS,
        not_comments=("#!",),
    ),
    "javascript": LangSpec(
        "tree_sitter_javascript",
        "language",
        functions=_JS_FUNCS,
        classes=frozenset({"class_declaration"}),
        wrappers=frozenset({"export_statement"}),
        assignments=_JS_ASSIGN,
    ),
    "typescript": LangSpec(
        "tree_sitter_typescript",
        "language_typescript",
        functions=_JS_FUNCS,
        classes=_TS_CLASSES,
        namespaces=frozenset({"internal_module"}),
        wrappers=frozenset({"export_statement"}),
        assignments=_JS_ASSIGN,
    ),
    "tsx": LangSpec(
        "tree_sitter_typescript",
        "language_tsx",
        functions=_JS_FUNCS,
        classes=_TS_CLASSES,
        namespaces=frozenset({"internal_module"}),
        wrappers=frozenset({"export_statement"}),
        assignments=_JS_ASSIGN,
    ),
    "go": LangSpec(
        "tree_sitter_go",
        "language",
        functions=frozenset({"function_declaration", "method_declaration"}),
        classes=frozenset({"type_declaration"}),
    ),
    "rust": LangSpec(
        "tree_sitter_rust",
        "language",
        functions=frozenset({"function_item"}),
        classes=frozenset({"impl_item", "struct_item", "enum_item", "trait_item"}),
        namespaces=frozenset({"mod_item"}),
    ),
    "java": LangSpec(
        "tree_sitter_java",
        "language",
        functions=frozenset({"method_declaration", "constructor_declaration"}),
        classes=frozenset({"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}),
    ),
    "c": LangSpec(
        "tree_sitter_c",
        "language",
        functions=frozenset({"function_definition"}),
        classes=frozenset({"struct_specifier", "union_specifier", "enum_specifier"}),
        need_body=frozenset({"struct_specifier", "union_specifier", "enum_specifier"}),
        not_comments=_PREPROCESSOR,
    ),
    "cpp": LangSpec(
        "tree_sitter_cpp",
        "language",
        functions=frozenset({"function_definition"}),
        classes=frozenset({"class_specifier", "struct_specifier", "union_specifier", "enum_specifier"}),
        namespaces=frozenset({"namespace_definition"}),
        wrappers=frozenset({"template_declaration"}),
        need_body=frozenset({"class_specifier", "struct_specifier", "union_specifier", "enum_specifier"}),
        not_comments=_PREPROCESSOR,
    ),
    "ruby": LangSpec(
        "tree_sitter_ruby",
        "language",
        functions=frozenset({"method", "singleton_method"}),
        classes=frozenset({"class", "module"}),
        comments=_HASH_COMMENTS,
        not_comments=("#!",),
    ),
    "php": LangSpec(
        "tree_sitter_php",
        "language_php",
        functions=frozenset({"function_definition", "method_declaration"}),
        classes=frozenset({"class_declaration", "interface_declaration", "trait_declaration", "enum_declaration"}),
        comments=("//", "/*", "*", "*/", "#"),
    ),
}


def supported(language: str | None) -> bool:
    return language in SPECS


@cache
def get_parser(language: str) -> ts.Parser:
    """Per-process parser cache: created lazily, so it is safe under Windows `spawn` process pools."""
    spec = SPECS[language]
    grammar = getattr(importlib.import_module(spec.module), spec.language_fn)()
    return ts.Parser(ts.Language(grammar))
