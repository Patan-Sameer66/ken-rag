"""File name -> (kind, language). Only these files are indexed; everything else is skipped."""

from __future__ import annotations

from pathlib import PurePosixPath

from ken.ingest.types import Kind

CODE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".sql": "sql",
    ".r": "r",
    ".jl": "julia",
    ".dart": "dart",
    ".ex": "elixir",
    ".exs": "elixir",
    ".hs": "haskell",
    ".vue": "vue",
    ".svelte": "svelte",
}
CODE_FILENAMES: dict[str, str] = {"dockerfile": "dockerfile", "makefile": "make", "rakefile": "ruby"}
PROSE_EXTENSIONS: dict[str, str] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".mdx": "markdown",
    ".txt": "text",
    ".rst": "rst",
    ".adoc": "asciidoc",
}
PROSE_FILENAMES = frozenset(
    {"readme", "license", "licence", "changelog", "contributing", "authors", "notice"}
)


def detect(rel_path: str) -> tuple[Kind, str | None] | None:
    """(kind, language) for an indexable file, None when ken does not index this type."""
    name = PurePosixPath(rel_path).name.lower()
    suffix = PurePosixPath(name).suffix
    if suffix == ".pdf":
        return "pdf", None
    if suffix == ".ipynb":
        return "notebook", "python"  # refined from notebook metadata at parse time
    if suffix in CODE_EXTENSIONS:
        return "code", CODE_EXTENSIONS[suffix]
    if suffix in PROSE_EXTENSIONS:
        return "prose", PROSE_EXTENSIONS[suffix]
    if name in CODE_FILENAMES:
        return "code", CODE_FILENAMES[name]
    if name in PROSE_FILENAMES:
        return "prose", "text"
    return None
