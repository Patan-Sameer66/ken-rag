"""What the agent reads when deciding whether to call ken. Wording matters more than code here (P7 HUMAN-GATE)."""

from __future__ import annotations

SERVER_INSTRUCTIONS = (
    "ken is a local semantic + keyword index of this codebase (code, docs, PDFs, notebooks). "
    "Prefer ken_search over grep/glob when you do not know the exact name or wording of what you need "
    "(concepts, behaviour, 'where is X handled'). Use ken_find_symbol when you know a function/class name. "
    "Results are snippets with exact path:line ranges; open the file to read more. Read-only."
)

SEARCH = (
    "Semantic + keyword search over the indexed codebase. Use it FIRST when you don't know the exact "
    "name or string you are looking for, e.g. 'where is authentication handled', 'code that retries "
    "failed HTTP requests', 'how are config files merged', or to find docs explaining a feature. "
    "Ranks by meaning, not only literal matches, so it finds code that grep misses. Returns the best "
    "chunks (functions, classes, doc sections) with file path, line range, symbol and a trimmed snippet. "
    "For a known exact string, grep is fine; for a known symbol name use ken_find_symbol."
)
SEARCH_QUERY = "What you are looking for, in natural language or by name (e.g. 'retry with backoff')."
SEARCH_K = "Number of results, 1-20 (default 5)."
SEARCH_LANG = "Only this language, e.g. 'python', 'typescript', 'markdown'."
SEARCH_PATH = "Only paths matching this glob or under this folder, e.g. 'src/api/**' or 'docs'."
SEARCH_TYPE = "Only this kind of chunk: function, method, class, module or doc."

FIND_SYMBOL = (
    "Find where a function, method or class is defined, by name. Exact matches first, then "
    "case-insensitive, then prefix matches. Accepts 'name' or 'Parent.name'. Fast, no embedding call, "
    "works even when semantic search is unavailable. Returns the definition's own lines."
)
FIND_SYMBOL_NAME = "Symbol name, e.g. 'load_settings' or 'Index.open'."
FIND_SYMBOL_TYPE = "Only this kind: function, method, class or module."

STATUS = (
    "Show the ken index for this project: root folder, file and chunk counts, embedding model, when it "
    "was last indexed, how many files changed since (stale) and the git commit. Use when search results "
    "look outdated or empty."
)
