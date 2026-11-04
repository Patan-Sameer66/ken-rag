# ken-rag — Project Spec v2 (with upgrades)

> Local code + docs search that understands your code. Use it from your terminal, or plug it into your AI agent. 100% local, private, zero infra.

This is the source of truth for the project. It replaces the v1 spec. Everything from v1 that still holds is kept; the changes are marked **[NEW]** or **[CHANGED]**. Read Section 0 first: it explains what changed and why.

---

## 0. What changed from v1 and why

**The trend (late 2026):** the major coding agents (Claude Code, Cursor, Devin) have mostly moved away from vector RAG for code. They run grep, read file trees and open files in a loop. Research shows grep inside a good agent loop matches embedding retrieval on many coding tasks. But grep has a blind spot: it only finds words you already know. "Where do we handle login?" returns nothing if the function is called `verify_session()`. Meaning-based search plus exact search beats either one alone, especially on large codebases.

**The competition:** "code-aware chunking" is no longer unique. CocoSearch (tree-sitter chunking, hybrid search, MCP server, .gitignore-aware) and skygrep (offline semantic search CLI on Ollama, tree-sitter chunking) already exist. What they lack: CocoSearch needs Docker + PostgreSQL; neither has a polished, Claude-Code-quality chat TUI; neither has git-native ergonomics as a core identity.

**The upgrades:**

| # | Upgrade | Why |
|---|---|---|
| 1 | **[NEW] `ken mcp` — MCP server mode** | Puts ken *inside* Claude Code / Cursor / Claude Desktop as their semantic search tool. Rides the agent trend instead of fighting it. A frontier model writes the answer; ken gets credit for the retrieval. |
| 2 | **[CHANGED] Hybrid search moved to v1** | Vector-only misses exact identifiers (`getUserToken`). Code needs meaning + exact match. LanceDB has native full-text search, so this is cheap. |
| 3 | **[CHANGED] `ken search` is the hero, not `ken chat`** | Fast, cited retrieval is where ken's quality is visible. 3B-model answers on real code are often mediocre — the first thing HN will test. |
| 4 | **[CHANGED] Embedder is chosen by benchmark, not locked** | nomic-embed-text is a general text model. qwen3-embedding:0.6b (in Ollama) covers programming languages and is a strong candidate. Pick the winner with numbers. |
| 5 | **[NEW] Retrieval eval harness** | Needed to pick the embedder, tune k/chunking, and to put real numbers ("ken vs grep") in the README. |
| 6 | **[CHANGED] Pitch leads with zero-infra + agent integration** | "One install, no Docker, no server" beats CocoSearch's setup. "Works in your terminal *and* your AI agent" is the new wedge. |

---

## 1. Goal

Build a local search-and-answer tool that a developer installs in one command, points at a folder (docs *or* a codebase), and immediately gets grounded, cited results from — in two ways:

1. **Standalone (offline):** `ken search`, `ken ask`, `ken chat` — retrieval plus a local Ollama LLM. No API keys, no cloud, nothing leaves the machine.
2. **Agent mode [NEW]:** `ken mcp` — ken serves retrieval to an AI agent (Claude Code, Cursor, Claude Desktop, any MCP client). The agent's model reasons and answers; ken supplies the right code chunks. This turns the user's existing agent into an agentic-RAG system with ken as its codebase memory.

**Star target:** 5k–10k. Achievable only through polish + a strong README with real benchmark numbers + a launch moment (Show HN / r/LocalLLaMA / r/ClaudeAI). Not through feature count. Scope discipline is part of the strategy.

**[CHANGED] One-line pitch for the README:**
> "Semantic code search that lives in your terminal — and in your AI agent. Local, private, zero setup."

Secondary line:
> "Grep finds what you can name. ken finds what you mean."

---

## 2. What makes ken-rag different (the moat)

1. **[NEW] Zero infra.** `uv tool install ken-rag` + Ollama. No Docker, no Postgres, no server process to babysit. LanceDB is embedded. This is a direct advantage over CocoSearch — say it loudly.
2. **[NEW] Two front-ends, one index.** The same index powers a polished offline TUI *and* an MCP server for agents. Users don't have to choose between "local" and "use my favourite agent."
3. **Code-aware chunking.** Chunk by semantic unit (function, class, method) with tree-sitter. No longer unique on its own, but table stakes that must be done *well* — it feeds everything else.
4. **[CHANGED] Hybrid retrieval for code.** Vector + keyword (BM25/full-text) with rank fusion and identifier-aware boosting. Finds code by meaning *and* by exact name.
5. **git-native ergonomics.** `ken add`, `ken status`, hash-based incremental indexing, `.gitignore` respect, later `ken sync` against git HEAD. Feels like git.
6. **Claude-Code-quality TUI.** Full-screen Textual chat, streaming tokens, rendered markdown, citations, scrollback.
7. **Zero-config defaults with hardware detection.** Detect RAM, auto-pick the right model.
8. **Correct-by-default RAG.** Proper `num_ctx`, benchmarked embedder, sane chunk sizes.

---

## 2b. Git integration goals

Unchanged from v1 — still a strong moat for the codebase use case.

There are two separate "git" ideas. Don't conflate them.

- **Git-like ergonomics** (the *feel*): `add`, `status`, `list`, hash-based change tracking.
- **Real git integration**: ken reads and understands the repo's git state.

### v1 (cheap, high-impact)
1. **Respect `.gitignore`** (plus `.kenignore`). Skip `node_modules`, `.venv`, `dist`, build artifacts, secrets.
2. **Detect "is this a git repo?"** and adapt — `ken add .` indexes the tracked source tree.
3. **Track by content, align with git.** `ken status` reads like `git status` ("3 modified, 1 untracked, 2 deleted since last index").

### v2 (announce as updates)
4. **Index only tracked files by default** (`git ls-files`), flag to include untracked.
5. **Commit-aware citations.** Store commit hash at index time; `ken status` warns "index is 12 commits behind HEAD."
6. **`ken sync`** — diff HEAD against the indexed commit, re-embed only changed files.
7. **Blame/history-aware answers (stretch).**

### Pitfalls
- Git is never **required**. Plain folders of docs must work. Degrade gracefully.
- Shell out to the `git` binary; fall back to filesystem mode if git isn't installed.
- Use `pathspec` for `.gitignore` parsing (nested ignores, negation). Don't hand-roll.

---

## 3. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Language | **Python 3.10+** | Best RAG/ML ecosystem |
| LLM runtime | **Ollama** | One-command install; wraps llama.cpp |
| Embedding model | **[CHANGED] Benchmark-picked: `nomic-embed-text` vs `qwen3-embedding:0.6b`** (both via Ollama) | Choose with the eval harness (Section 5.7). Ship the winner as default. Both run in Ollama → still a single runtime, no torch. |
| Default LLM (standalone mode) | **qwen2.5:3b**, RAM-based fallback to **qwen2.5:1.5b** / **llama3.2:1b** | Best instruction-following per parameter on weak hardware. Re-check for a newer small model before launch. |
| Vector store | **LanceDB** | Embedded, persists to disk, **[NEW] native full-text search** for hybrid retrieval |
| CLI framework | **Typer** | Clean `ken add/ask/chat/search/mcp` structure |
| TUI | **Textual** + **Rich** | The Claude-Code feel |
| PDF parsing | **PyMuPDF** | Fast text extraction |
| Code parsing | **tree-sitter** (`tree-sitter-language-pack` or per-language grammars); Python `ast` fallback for `.py` | Language-agnostic semantic chunking |
| Ignore rules | **pathspec** | Correct `.gitignore` semantics |
| **[NEW] MCP server** | **Official MCP Python SDK** (`mcp` package, FastMCP-style), **stdio transport** | Standard; works with Claude Code, Claude Desktop, Cursor, others |
| Install | **`uv tool install ken-rag`** / **`pipx install ken-rag`** | Isolated, one command |
| Orchestration framework | **None — hand-written pipeline** | Full control over chunking and retrieval |

**Embedder notes:**
- The embedder's job is *retrieval* (text → vectors). It never writes answers.
- **Never hardcode vector dimensions.** nomic-embed-text = 768; qwen3-embedding:0.6b = 1024. Read the dimension from the model at index creation and store it with the embedder name in index metadata.
- Query and documents **must** use the same embedder. Refuse mismatched queries with a clear message ("index built with X, run `ken reindex` to switch to Y").

---

## 4. Architecture

### 4.1 One core, two front-ends [NEW]

```
                       ┌──────────────────────────────────────────┐
  ken add <path> ───▶  │  CORE                                    │
                       │  walk → parse → chunk → embed → LanceDB  │
                       │  search(): hybrid (vector + FTS) + fuse  │
                       └──────────────┬───────────────────────────┘
                                      │
             ┌────────────────────────┴────────────────────────┐
             ▼                                                 ▼
   STANDALONE (offline)                              AGENT MODE (ken mcp)
   ken search / ask / chat                           MCP stdio server
   retrieval + local Ollama LLM                      retrieval ONLY
   ken writes the answer                             the agent's model
                                                     (Claude, GPT, …)
                                                     writes the answer
```

- The core knows nothing about UIs. `search()` returns structured results; front-ends format them.
- Ollama is required in both modes (for query embeddings). The generative LLM is only needed in standalone mode.
- In agent mode, ken does **not** choose or configure the agent's model and needs no API keys.

### 4.2 Ingest pipeline

```
ken add <path>
  └─> walk (git-aware, ignore rules) → per-filetype parser → raw text
        └─> CHUNK (tree-sitter for code, recursive-overlap for prose)
              └─> embed via Ollama (batched)
                    └─> store in LanceDB: vector + chunk_text + FTS index
                          metadata = {file_path, file_type, language, chunk_index,
                                      content_hash, line_start, line_end,
                                      symbol_name, symbol_type, parent_symbol}
```

### 4.3 Retrieval pipeline [CHANGED]

```
query
  ├─> embed with the index's embedder ──▶ vector search (top 20–50)
  └─> tokenize ──────────────────────────▶ full-text / BM25 search (top 20–50)
        └─> fuse with Reciprocal Rank Fusion (RRF)
              └─> boosts: exact symbol_name match, identifier-shaped query tokens
                    └─> dedupe overlapping chunks from the same file
                          └─> top-k (default 5)
                                └─> (v2) rerank with a small reranker
```

**Identifier detection:** if the query contains camelCase, snake_case, PascalCase, dotted paths or `foo()` shapes, weight the keyword side more heavily and boost exact `symbol_name` matches. Pure natural-language queries lean on vectors.

### 4.4 Standalone answer pipeline

```
top-k chunks → prompt (system + chunks with sources + question)
  → stream from Ollama with num_ctx >= 8192
    → render markdown + citations (file:line_start-line_end, symbol)
```

### Key invariants
- Same embedder for query and documents. Stored in index metadata. Enforced.
- Vector dimension read from the model, never hardcoded.
- Always raise `num_ctx` (>= 8192) on generation calls.
- Always return citations (file path + line range + symbol when known).
- The FTS index and vector rows are updated together. A chunk never exists in one and not the other.

---

## 5. CRITICAL FEATURES — build these carefully

### 5.1 Code-aware chunking
- For source files, chunk by **function / method / class** with tree-sitter (`ast` as a `.py` fallback).
- Metadata carries `symbol_name`, `symbol_type`, `parent_symbol`, `line_start`, `line_end`, so citations read: "`AuthService.verify_token` (method), auth.py lines 40–72".
- Huge functions: sub-split, but prepend the signature + docstring as a header on every sub-chunk.
- Top-level code between definitions (imports, constants, module docstring): group into a "module header" chunk per file.
- Small adjacent functions can be merged up to a size limit so tiny chunks don't flood results.
- Unsupported languages / parse failures: fall back to line-window chunking with overlap and record the fallback (shown in `ken status`).
- Prose (`txt`, `md`, `pdf`): recursive split ~300–800 tokens, 10–15% overlap, respect headers and paragraphs, never cut mid-sentence.
- Respect the embedder's context window when sizing chunks (both candidates handle long inputs, but cap chunk size anyway).

### 5.2 File tracking / incremental re-index
- `content_hash` per file. Re-embed only changed files; delete + re-add their chunks (vector rows **and** FTS entries).
- Foundation for `ken status`.
- No orphaned chunks, no stale duplicates. Write tests for add → edit → delete → re-add cycles.

### 5.3 Hybrid retrieval [CHANGED — now v1]
- Vector search + LanceDB full-text search, fused with RRF (k≈60 is a standard starting constant).
- Identifier-aware weighting and exact-symbol boost (Section 4.3).
- Default `k=5`; configurable.
- `ken search --explain` shows, per result: vector rank, keyword rank, fused score, which boosts fired. Best debugging tool and a trust signal.
- Filters: `--lang`, `--path <glob>`, `--type function|class|method|doc`.

### 5.4 `ken mcp` — MCP server mode [NEW]

**What it is:** `ken mcp` starts an MCP server over stdio. MCP clients (Claude Code, Claude Desktop, Cursor, etc.) launch it and can call ken's tools. ken serves retrieval only — the agent's model does the reasoning and answering. This makes the user's agent an agentic-RAG system with ken as one of its tools, next to the agent's own grep and file reading.

**Setup the README should show:**
```bash
# Claude Code
claude mcp add ken -- ken mcp

# Claude Desktop / Cursor: add to the MCP config
{
  "mcpServers": {
    "ken": { "command": "ken", "args": ["mcp"] }
  }
}
```

**Project resolution:** by default use the index for the current working directory (walk up to find the nearest indexed root, like git finds `.git`). Allow `ken mcp --project <path>`.

**Tools to expose (v1 — all read-only):**

| Tool | Input | Returns |
|---|---|---|
| `ken_search` | `query` (str), `k` (int, default 5, max 20), optional `lang`, `path_glob`, `symbol_type` | List of results: `file_path`, `line_start`, `line_end`, `symbol_name`, `symbol_type`, `score`, `snippet` |
| `ken_find_symbol` | `name` (str), optional `symbol_type` | Exact / prefix matches on `symbol_name` with locations — fast, no embedding call |
| `ken_status` | none | Index root, file/chunk counts, embedder, last indexed time, stale files count, git commit (v2) |

**Tool descriptions matter.** The agent decides when to call ken from the description. Write them so the agent knows when ken beats grep, e.g.: *"Semantic + keyword search over the indexed codebase. Use when you don't know the exact name of what you're looking for (e.g. 'where is authentication handled', 'code that retries failed HTTP requests'). Returns file paths and line ranges. For a known exact string, grep is fine."*

**Output rules:**
- Compact and token-aware: snippets trimmed to a budget (e.g. ~40 lines or ~1,500 chars per result, configurable), always with exact `path:line` so the agent can open the full file itself.
- Stable, plain-text-friendly format (structured content plus a readable text rendering).
- Never return the whole file.

**Freshness:**
- Option `--auto-refresh` (default on): before answering `ken_search`, cheaply check hashes/mtimes of indexed files and re-index changed ones if the count is small (e.g. ≤ 20 files); otherwise answer from the index and flag "N files stale — run `ken add`" in the result.
- Never block an agent call for a full re-index.

**Failure handling:**
- Ollama not running → return a clear tool error ("ken needs Ollama running for search: start it with `ollama serve`"), don't crash the server.
- No index for this directory → tell the agent to ask the user to run `ken add .`.
- `ken_find_symbol` and FTS-only search must still work if Ollama is down (degraded mode: keyword only, flagged in the result).

**Safety:**
- Read-only in v1. No tool writes, deletes or indexes outside the configured root.
- Respect the same ignore rules as indexing — never serve chunks from ignored or secret files.
- Never log query contents to anything except local debug logs, off by default.

**v2 ideas for MCP:** `ken_add` / `ken_sync` tools (with confirmation), `ken_related` (chunks similar to a given file:line), MCP resources for indexed files, HTTP transport.

### 5.5 The TUI "typing feel" (`ken chat`)
- Full-screen Textual app: scrollable history, multi-line input, up-arrow history, `/exit`, `/clear`, `/sources`.
- Stream tokens from Ollama.
- Render markdown and code blocks with syntax highlighting.
- Spinner/status while retrieving; show first-token latency.
- **[NEW]** `/search <q>` inside chat shows raw retrieval results without generating.
- **[NEW]** Every answer shows the cited chunks, collapsible.

### 5.6 Setup / onboarding (`ken setup`)
1. Install (`uv tool install ken-rag`), run `ken` or `ken setup`.
2. Friendly intro: what it is, 100% local.
3. Check Ollama. Missing → show the exact install command for the OS. Don't crash.
4. Detect RAM; recommend + pull the default LLM. Never require a choice.
5. Pull the default embedder.
6. **[NEW]** Detect Claude Code / Claude Desktop / Cursor on the machine and offer: "Add ken to Claude Code? (runs `claude mcp add ken -- ken mcp`)". Show the config snippet for others.
7. Confirm: "Setup done — try `ken add .` then `ken search "..."`".

### 5.7 Retrieval eval harness [NEW]
The numbers from this go in the README and decide the defaults.

- **Dataset:** 2–3 popular open-source repos of different languages (e.g. one Python, one TypeScript, one Go). For each, 30–50 questions mapped to the expected file + symbol. Mix question types:
  - Conceptual ("where are retries handled?")
  - Exact identifier ("what does `parse_config` do?")
  - Cross-file ("how does a request get from the router to the DB?")
  - Docs/prose questions on the repo's README/docs.
- **Metrics:** Recall@5, Recall@10, MRR, median query latency, index build time, index size.
- **Compare:**
  - Embedders: nomic-embed-text vs qwen3-embedding:0.6b (optionally embeddinggemma).
  - Retrieval: vector-only vs keyword-only vs hybrid.
  - Chunking: tree-sitter vs fixed-window.
  - Baseline: ripgrep with the query's keywords.
- **Command:** `ken eval <dataset.yaml>` (dev-only is fine; doesn't need to be a user-facing feature).
- **README output:** a small table: "ken hybrid vs vector-only vs grep — Recall@5 on X questions across 3 repos."

### 5.8 Correct Ollama defaults
- `num_ctx` >= 8192 on generation.
- Ollama not running → clear message, offer to start it.
- Stream responses. Reasonable timeouts. Clear errors when a model isn't pulled.
- Batch embedding calls during indexing; show progress with Rich.

---

## 6. Commands

### v1 (launch)

| Command | Purpose |
|---|---|
| `ken setup` | Onboarding: Ollama check, RAM detection, pull models, **[NEW]** offer MCP registration |
| `ken add <path>` | Incremental ingest; git-aware; respects `.gitignore`/`.kenignore` |
| **`ken search "<q>"`** | **[HERO]** Hybrid retrieval, no LLM. Fast, cited. `--explain`, `--lang`, `--path`, `--type`, `--json` |
| `ken ask "<q>"` | One-shot answer with citations (local LLM) |
| `ken chat` | Full-screen Textual chat (local LLM) |
| **`ken mcp`** | **[NEW]** Start MCP server (stdio) for agents |
| `ken status` | Index summary + changed/new/deleted files (git-status feel), embedder, parse fallbacks |
| `ken list` | Indexed files (count, type, last indexed) |
| `ken model` | Show / switch / pull the active LLM |

`ken search --json` matters: it makes ken scriptable and usable by any tool, MCP or not.

### v2 (announce as updates)
`ken sync` (git-diff re-index), commit-aware citations, `ken reindex` (needed when switching embedders), `ken remove` / `ken clear`, `ken config`, `ken tree`, reranking, MCP write tools (`ken_add`, `ken_sync`), MCP HTTP transport, optional API-model backend for `ken chat` (user-supplied key; local stays default), docx/xlsx, PDF OCR, blame/history-aware answers.

---

## 7. File type support

**v1:** `.txt`, `.md`, `.pdf` (text), code (`.py`, `.js`, `.ts`, `.tsx`, `.go`, `.rs`, `.java`, `.c`, `.cpp`, `.h`, `.rb`, `.php`, …).

**v2+:** `.docx`, `.xlsx`, PDF with images (OCR), config formats with structure-aware chunking (YAML/TOML/JSON).

Nail four categories rather than half-handle twelve. Each new type is an update to post about.

---

## 8. Scope discipline

The biggest risk is still building too much before launch. The test for any feature:

> "Does the headline — *semantic code search in your terminal and in your AI agent, local and zero-setup* — need this on day one?"

If no → v2.

Notes:
- `ken mcp` **is** in v1 because it's part of the headline and is small (~50–150 lines on top of `search()`).
- Hybrid search **is** in v1 because the headline is "finds code" and vector-only fails on identifiers.
- The eval harness **is** in v1 because the README numbers are the launch.
- Reranking, git sync, extra file types are **not**.

---

## 9. Build order

1. **Core pipeline, no UI:** `add` (prose chunking) → embed → LanceDB → `search` (vector-only) with citations. Prove it end to end.
2. **Code-aware chunking** with tree-sitter. Test on a real repo.
3. **Hybrid search:** LanceDB FTS + RRF + identifier boost + `--explain`.
4. **Eval harness:** build the dataset, compare embedders/retrieval modes, lock the defaults with data.
5. **File tracking + incremental `add`, `ken status`, `ken list`, `.gitignore`/`.kenignore`, git detection.**
6. **`ken mcp`:** three read-only tools, auto-refresh, graceful failures. Test in Claude Code on a real repo — does the agent actually choose `ken_search` for conceptual questions? Iterate on tool descriptions until it does.
7. **`ken ask` + `ken setup`** (Ollama checks, RAM detection, MCP registration offer).
8. **`ken chat`** Textual UI with streaming. Polish the typing feel.
9. **README + demos + launch.**

---

## 10. Launch plan [NEW]

- **README top section:** pitch line → 20-second GIF of `ken search` → install in two lines → "Use with Claude Code" one-liner.
- **Two demos (asciinema/GIF):**
  1. Terminal: `ken add .` on a well-known repo → `ken search "where are retries handled"` → instant cited results → `ken chat` streaming answer.
  2. Agent: Claude Code with ken registered, asked a conceptual question, calling `ken_search` and landing on the right function where plain grep would have needed several guesses.
- **Benchmark table** from the eval harness: hybrid vs vector vs grep, Recall@5.
- **Comparison table** (honest): ken vs CocoSearch vs skygrep vs AnythingLLM — install steps, infra needed, MCP support, TUI, git awareness.
- **Channels:** Show HN, r/LocalLLaMA, r/ClaudeAI, r/commandline. Post the agent demo where agent users are; the offline demo where local-LLM users are.
- **Follow-up wave:** each v2 feature (`ken sync`, reranker, commit-aware citations) is a post.

---

## 11. Known pitfalls

From v1:
- Tiny `num_ctx` → bad answers.
- Mismatched embedder between ingest and query → broken retrieval.
- Naive character splitting on code.
- Making users pick a model with no guidance.
- Crashing when Ollama isn't installed/running.
- Orphaned/duplicate chunks after edits.
- Indexing `node_modules` / `.venv` / build junk.
- Making git a hard requirement.
- Shipping a web UI "to be safe."

New in v2:
- **Hardcoding vector dimensions** (768 vs 1024) → broken index on embedder switch.
- **Vector and FTS indexes drifting apart** → results that point at deleted code.
- **Vague MCP tool descriptions** → the agent never calls ken and just greps. Test with a real agent.
- **Dumping huge snippets into MCP results** → burns the agent's context; agents stop trusting the tool.
- **Blocking MCP calls on a full re-index** → agent timeouts.
- **Serving chunks from secrets or ignored files over MCP.**
- **Leading the pitch with `ken chat`** → reviewers judge ken by 3B-model answer quality. Lead with search and agent mode.
- **Claiming "better than grep" without numbers.** Show the eval table or don't claim it.
