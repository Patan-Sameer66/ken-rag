<div align="center">

# ken

Semantic code search for your terminal and your AI agent. Runs locally, no account, no cloud.

[![CI](https://github.com/Patan-Sameer66/ken-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Patan-Sameer66/ken-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-555)
![MCP](https://img.shields.io/badge/MCP-Claude%20Code%20%7C%20Cursor-8A2BE2)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Install](#install) · [Usage](#usage) · [AI agents](#using-ken-from-an-ai-agent) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Privacy](#privacy-and-safety)

</div>

---

Grep is great when you know the name of the thing. ken is for when you don't.

Ask it "where are retries handled" and it finds the function, even if that function is called
`with_backoff` and the word "retry" never appears. It indexes code, Markdown, PDFs and notebooks on your
own machine and searches them by meaning and by name at the same time.

You can use it three ways: search from the terminal, ask a local LLM questions about your code (answers
come with citations), or plug it into Claude Code or Cursor as a `ken_search` tool. Models run in
[Ollama](https://ollama.com), and that's the only thing ken ever talks to over the network.

<!-- DEMO: docs/demos/search.gif (record with `vhs docs/demos/search.tape`) -->

## Install

You'll need [uv](https://docs.astral.sh/uv/getting-started/installation/) (it fetches Python 3.10–3.14 for
you) and [Ollama](https://ollama.com/download) running locally. git is optional; ken uses it for
git-aware status if it's there.

```bash
git clone https://github.com/Patan-Sameer66/ken-rag.git && cd ken-rag
uv tool install .              # puts `ken` on your PATH
ken setup                      # checks Ollama, picks models for your RAM/GPU, offers to download them
```

`ken setup` asks before it installs or registers anything. If you'd rather skip it,
`ollama pull nomic-embed-text` gets you the default embedder (274 MB).

## Usage

```bash
cd your-project
ken add .                                # index it (incremental; keyword search works right away)
ken search "where are retries handled"   # semantic + keyword search, no LLM needed
ken ask "how are config files merged?"   # answer with [n] citations
ken chat                                 # full-screen chat (/search, /sources, /clear, /exit)
ken status                               # what changed since the last index, git-status style
```

The full command list:

| Command | What it does |
|---|---|
| `ken add <path>` | Index a project (incremental, by content hash) |
| `ken search <query>` | Search, results cited as `path:lines` |
| `ken ask <question>` | Ask a local LLM, answer grounded in your code |
| `ken chat` | Chat about your code in a terminal UI |
| `ken status` / `ken list` | Index health and changes / indexed projects |
| `ken reindex` / `ken clear` | Rebuild an index / delete it |
| `ken model ...` | Switch the LLM or embedder, pull ONNX models |
| `ken mcp` | Run as an MCP server |
| `ken eval` | Run the retrieval benchmark on a dataset |

If Ollama is down, search falls back to keyword-only results and tells you that's what happened.

## Using ken from an AI agent

For Claude Code it's one line:

```bash
claude mcp add ken -- ken mcp
```

There's also a Claude Code plugin. It adds the same MCP server plus a skill that nudges Claude to use
`ken_search` instead of grep for "where is X" questions:

```text
/plugin marketplace add Patan-Sameer66/ken-rag
/plugin install ken@ken
```

Cursor has a [one-click install](cursor://anysphere.cursor-deeplink/mcp/install?name=ken&config=eyJjb21tYW5kIjoia2VuIiwiYXJncyI6WyJtY3AiXX0=).
For Claude Desktop or any other MCP client, add this to its config:

```json
{ "mcpServers": { "ken": { "command": "ken", "args": ["mcp"] } } }
```

The agent gets three read-only tools: `ken_search` (by meaning and keywords), `ken_find_symbol` (definitions
by name, no model call) and `ken_status`. If you've edited a few files since the last index, ken
re-indexes them before searching.

A caveat: on small repos Claude Code usually reaches for its built-in Grep anyway. In my tests it
picked ken 0 times out of 5 when I didn't mention it. Say "use ken to find ..." and it will, and you get
cited results in a single call.

## How it works

```mermaid
flowchart LR
    A[Your repo] --> B[Walker<br/>.gitignore + secret filter]
    B --> C[Chunker<br/>tree-sitter, headings, pages, cells]
    C --> D[Embedder<br/>Ollama or ONNX]
    D --> E[(LanceDB<br/>in .ken/)]
    Q[Query] --> F[Hybrid retrieval<br/>vector + full-text + RRF]
    E --> F
    F --> G[ken search]
    F --> H[ken ask / chat<br/>local LLM + citations]
    F --> I[MCP tools]
```

Code is split with tree-sitter along function, method and class boundaries. That works for Python,
JavaScript, TypeScript/TSX, Go, Rust, Java, C, C++, Ruby and PHP. Prose is split at headings, PDFs by page,
notebooks by cell. Every chunk is embedded with a short header (path, symbol, signature, relevant imports),
which turned out to matter a lot. In the eval below, dropping the headers cost 10 points of Recall@5.

A search runs vector search and full-text search side by side and merges the two rankings with weighted
reciprocal rank fusion. Exact symbol matches get a boost, and queries that look like identifiers lean on
the keyword side. A cross-encoder reranker is available but off by default (the benchmarks explain why).

`ken ask` gives the LLM the matching chunk plus an outline of the class or file around it, and a repo map
on the first question. The model can then call `search`, `find_symbol`, `read_lines` and `grep` against the
index, up to 6 steps. Afterwards ken checks the answer and flags any citation that points at a file or
symbol that isn't actually there. Every chunk the model was given is listed under the answer, cited or
not, so you can check it even when a small model forgets to cite.

Everything is stored in LanceDB under `.ken/` in your project. Re-indexing only touches files whose content
hash changed. `ken reindex` builds a fresh index on the side and swaps it in when it's done.

## Benchmarks

Retrieval eval on this repository: 30 hand-written questions
([`eval/datasets/ken-self.yaml`](eval/datasets/ken-self.yaml)), on an 8-core machine with no GPU.

| Config | Recall@5 | Recall@10 | MRR | p50 query |
|---|---:|---:|---:|---:|
| ken hybrid, `nomic-embed-text` (default) | 93% | 97% | 0.67 | 47 ms |
| ken hybrid, `qwen3-embedding:0.6b` | 97% | 97% | 0.75 | 77 ms |
| ken vector-only, `nomic-embed-text` | 90% | 93% | 0.65 | 41 ms |
| ken keyword-only (no embedder) | 87% | 93% | 0.62 | 9 ms |
| grep-style keyword baseline\* | 57% | 60% | 0.28 | 26 ms |

<sub>\* pure-Python fallback of the ripgrep baseline (ripgrep wasn't on the PATH).</sub>

qwen3 scores a bit higher, but 4 points of Recall@5 is one question out of 30. nomic indexes and queries
about 1.6x faster on CPU and is less than half the download, so it's the default. If you have a GPU,
qwen3 is worth trying.

The reranker (`BAAI/bge-reranker-base`) made things worse on this dataset and took about 6.6 s per query on
CPU. It stays off.

Keep in mind this is one Python repo and 30 questions. Other languages and an agent with-vs-without-ken
comparison haven't been measured yet (the harness for the latter is in
[`eval/agent-bench/`](eval/agent-bench/)). Run `ken eval` to reproduce; results land in `eval/results/`.

## Privacy and safety

ken writes in two places: the index in `<project>/.ken/` and its config in your user config dir. There's
no telemetry. The only outbound connection is to the Ollama host, and a test enforces that: it runs
`add`, `search` and `ask` end to end with every other connection blocked
([`tests/integration/test_network_block.py`](tests/integration/test_network_block.py)).

Secret files are skipped before `.gitignore` is even consulted (`.env*`, keys, credentials files and
similar). Chunks that look like they contain keys are dropped, and `ken status` reports them. Results are
checked against the ignore rules and the secret scanner again before they're shown to you or sent to an
agent.

A repo you cloned can't point ken somewhere else: a project's `.ken/config.toml` can only aim Ollama at
localhost. Queries aren't logged unless you pass `--debug --debug-queries`.

## Models

Defaults live in [`src/ken/defaults.toml`](src/ken/defaults.toml) (LLM tiers by hardware) and
[`src/ken/models/profiles.toml`](src/ken/models/profiles.toml) (embedder prompt templates).

```bash
ken model use <llm>              # switch the answer model
ken model embedder <model>       # switch the embedder (asks to reindex)
```

For in-process ONNX embedders and rerankers, install with `uv tool install '.[onnx]'` and run
`ken model pull --onnx <name>`. That command is the only time ken downloads anything.

## Development

```bash
uv sync
uv run pytest -q                   # unit + integration tests, no Ollama or network needed
uv run ruff check .
scripts/run-docker-scenarios.sh    # clean-machine scenarios (Docker)
```

```text
src/ken/
├── ingest/   walk files, parse, secret-scan
├── chunk/    tree-sitter, prose, PDF and notebook chunkers
├── models/   Ollama and ONNX embedders and LLMs, model profiles
├── store/    LanceDB storage, incremental index
├── search/   hybrid retrieval, fusion, rerank
├── answer/   answers, agent tool loop, citation checks
├── mcp/      MCP server
├── tui/      terminal chat UI
├── eval/     retrieval and agent benchmarks
└── cli/      the `ken` command
```

CI runs on Linux, macOS and Windows with Python 3.10, 3.12 and 3.14.

## License

[MIT](LICENSE)
