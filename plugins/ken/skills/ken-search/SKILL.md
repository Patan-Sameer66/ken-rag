---
name: ken-search
description: Find code by meaning in the current project with ken's local index. Use when you need to locate where something is handled or implemented and do not know the exact name or string (e.g. "where are retries handled", "code that validates tokens", "how are config files merged"), or to find the definition of a known function/class. Prefer ken_search over repeated grep/glob guesses; use grep for exact strings you already know.
---

# ken search

ken has indexed this project locally (code, docs, PDFs, notebooks). Three read-only MCP tools:

- `ken_search(query, k=5, lang?, path_glob?, symbol_type?)` — semantic + keyword search. Describe what you
  need in words; identifiers in the query are boosted. Returns chunks with exact `path:start-end`.
- `ken_find_symbol(name, symbol_type?)` — where a function/class/method is defined (`name` or `Parent.name`).
  No model call; works even when semantic search is unavailable.
- `ken_status()` — index root, file/chunk counts, stale files, embedder.

How to use them well:

1. Start with `ken_search` for conceptual questions; read the cited lines with your file tools before
   answering. Narrow with `path_glob` (e.g. `src/api/**`) or `lang` when results are noisy.
2. Use `ken_find_symbol` as soon as you know a name.
3. If a result says the index has stale files or is keyword-only, tell the user (they can run `ken add .`
   or start Ollama); do not run it yourself.
4. If a tool says there is no index, ask the user to run `ken add .` in the project folder.
