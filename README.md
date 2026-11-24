# ken

**Semantic code search that lives in your terminal — and in your AI agent. Local, private, zero setup.**

ken indexes a codebase (code, Markdown, PDFs, notebooks) on your machine and finds things by *meaning*
and by *name*: "where are retries handled" lands on the function even when it is called `with_backoff`.
Use it from the terminal, ask a local LLM about your code, or give Claude Code / Cursor a `ken_search`
tool so your agent stops grepping blind. Nothing leaves your machine: models run in
[Ollama](https://ollama.com), and the only network connection ken makes is to that Ollama host.

<!-- DEMO: docs/demos/search.gif (record with `vhs docs/demos/search.tape`) -->

## Install

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) (it fetches a suitable Python,
3.10–3.14), [Ollama](https://ollama.com/download) running locally, and git (optional, for git-aware status).
Works on Linux, macOS and Windows.

```bash
git clone <this repo> ken-rag && cd ken-rag
uv tool install .                    # puts `ken` on your PATH (once published: `uv tool install ken-rag`)
ollama pull nomic-embed-text         # the default embedder (274 MB); `ken setup` can do this for you
ken setup
```

`ken add` needs Ollama and the embedder for the first index; if Ollama is down later, search falls back to
keyword results and says so. `ken setup` checks Ollama, picks a model for your RAM/GPU, offers to download it, and offers to register
ken with Claude Code. It never installs or registers anything without asking.

## Use it

```bash
cd your-project
ken add .                              # index (incremental; keyword search works before embedding finishes)
ken search "where are retries handled" # hybrid semantic + keyword search, cited path:lines, no LLM
ken ask "how are config files merged?" # grounded answer from a local LLM, with [n] citations
ken chat                               # full-screen chat (/search, /sources, /clear, /exit)
ken status                             # what changed since the last index (git-status style)
```

### With Claude Code (MCP)

```bash
claude mcp add ken -- ken mcp
```

Or as a Claude Code plugin (MCP server + a skill that tells Claude when to prefer `ken_search` over grep):
`/plugin marketplace add <this repo>` then `/plugin install ken@ken`.

Cursor: [one-click install](cursor://anysphere.cursor-deeplink/mcp/install?name=ken&config=eyJjb21tYW5kIjoia2VuIiwiYXJncyI6WyJtY3AiXX0=),
or add to the MCP config (Claude Desktop too):

```json
{ "mcpServers": { "ken": { "command": "ken", "args": ["mcp"] } } }
```

Tip: Claude Code loads MCP tools on demand and, on small repos, usually answers with its built-in Grep
instead (measured: 0 of 5 unprompted conceptual questions on a 79-file repo, even with a `CLAUDE.md` hint).
When you ask for it ("use ken to find ..."), it calls `ken_search` and gets cited results in one call.

Tools: `ken_search` (meaning + keywords), `ken_find_symbol` (definitions by name, no model call),
`ken_status`. All read-only. Small edits are re-indexed automatically before a search; if Ollama is down,
search falls back to keyword results and says so.

## How it works

- **Chunking** by syntax tree (tree-sitter: Python, JavaScript, TypeScript/TSX, Go, Rust, Java, C, C++,
  Ruby, PHP) — functions, methods, classes; prose by headings; PDFs by page; notebooks by cell. Each chunk
  is embedded with a small header (path, symbol, signature, relevant imports).
- **Hybrid retrieval** — vector search + full-text search fused with weighted reciprocal rank fusion,
  exact-symbol boosts, identifier-aware query weighting. Optional cross-encoder rerank.
- **Answers** — small-to-big context (the hit plus its enclosing class/file outline), a repo map on the first
  question, an agentic tool loop (`search`, `find_symbol`, `read_lines`, `grep` — all served from the index,
  max 6 steps), and a post-check that flags citations that do not exist or name code that is not in the source.
- **Storage** — LanceDB in `.ken/` inside your project. Incremental by content hash; `ken reindex` rebuilds
  and switches atomically.

## Privacy and safety

- The index lives in `<project>/.ken/`; config in your user config dir. ken writes nowhere else.
- No telemetry. The only outbound connection is to the Ollama host. This is tested: a network-block test
  runs the full `add → search → ask` flow with every other connection forbidden
  (`tests/integration/test_network_block.py`).
- Secrets: a built-in deny list (`.env*`, keys, credentials files…) applies before `.gitignore`; chunks
  matching key patterns are dropped and reported in `ken status`. Search results are re-checked against the
  current ignore rules and the secret scanner before they are shown or sent to an agent.
- A cloned repository cannot redirect ken: a project `.ken/config.toml` may only point Ollama at localhost.
- Query text is never logged unless you pass `--debug --debug-queries`.

## Numbers (measured so far)

Offline retrieval eval on this repository (30 hand-written questions, `eval/datasets/ken-self.yaml`), CPU-only
machine (8 cores, no GPU). Decision and full tables: `eval/DECISION.md`.

| config | Recall@5 | Recall@10 | MRR | p50 query |
|---|---:|---:|---:|---:|
| ken hybrid, `nomic-embed-text` (default) | 93% | 97% | 0.67 | 47 ms |
| ken hybrid, `qwen3-embedding:0.6b` | 97% | 97% | 0.75 | 77 ms |
| ken vector-only, `nomic-embed-text` | 90% | 93% | 0.65 | 41 ms |
| ken keyword-only (no embedder) | 87% | 93% | 0.62 | 9 ms |
| grep-style keyword count baseline* | 57% | 60% | 0.28 | 26 ms |

\* pure-Python fallback of the ripgrep baseline (ripgrep was not on the PATH).

The optional cross-encoder reranker (`BAAI/bge-reranker-base`) lowered Recall@5 on this dataset and costs ~6.6 s
per query on CPU, so it is off by default.

Not measured yet, and therefore not claimed: other languages/repos, and the Claude Code with-vs-without-ken agent
benchmark (`eval/agent-bench/`, results will go to `eval/AGENT-BENCH.md`).

## Models

Defaults live in `src/ken/defaults.toml` (LLM tiers by hardware) and `src/ken/models/profiles.toml`
(embedder prompt templates). Switch with `ken model use <llm>` and `ken model embedder <model>` (the latter
asks to reindex). In-process ONNX embedders/rerankers via `uv tool install 'ken-rag[onnx]'` and
`ken model pull --onnx <name>` — downloads only happen when you run that command.

## Development

```bash
uv sync
uv run pytest -q                   # unit + integration tests, no Ollama or network needed
uv run ruff check .
scripts/run-docker-scenarios.sh    # clean-machine scenarios (Docker)
```

CI runs the suite on Linux, macOS and Windows with Python 3.10–3.14. MIT licensed.
