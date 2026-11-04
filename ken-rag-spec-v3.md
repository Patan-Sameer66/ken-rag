# ken-rag — Spec v3 (amendments to v2)

> Read `ken-rag-spec-v2.md` first. This file **overrides** v2 wherever they differ. Together they are the source of truth.
> Date: 2026-11-04.

---

## A. Core principle: models are swappable

Neither the LLM ("brain") nor the embedder is fixed. No model name, vector dimension, prefix, or context size is hardcoded in logic.

### A.1 Embedder profiles
```toml
# built-in profiles shipped in ken/models/profiles.toml; user overrides in config
[embedders."nomic-embed-text"]
query_template   = "search_query: {text}"
doc_template     = "search_document: {text}"
max_input_tokens = 2048

[embedders."qwen3-embedding:0.6b"]
query_template   = "Instruct: Given a code search query, retrieve relevant code\nQuery: {text}"
doc_template     = "{text}"
max_input_tokens = 8192
```
- Unknown model → generic profile (`{text}` both sides, 2048 tokens). User can add a profile in config.
- Vector dimension: detected at index creation by embedding a probe string.
- Index metadata stores `{embedder_name, profile_hash, dim, schema_version}`. Mismatch → refuse with "run `ken reindex`".
- Changing the LLM never requires a reindex. Changing the embedder always does.

### A.2 LLM backend
- `LLMBackend` protocol: `stream(messages, options) -> Iterator[str]`, `chat_with_tools(...)`, `info() -> ModelInfo`.
- v1 implementation: Ollama. v1.1: OpenAI-compatible (user key; local stays default).
- `num_ctx` = min(model `context_length` from `/api/show`, configured value); floor 8192 when the model supports it.
- Prompt budget for chunks is computed from `num_ctx` − system prompt − history − answer reserve. Never a fixed k.
- Hardware detection only chooses the **default**. Tier table is config data, not code.

### A.3 Embedding backends
- Default: Ollama `/api/embed` (batched).
- Optional: in-process ONNX via `fastembed` (extra: `ken-rag[onnx]`), shared with the reranker.
- fastembed models download from HuggingFace **only** via explicit `ken model pull --onnx <name>`; runtime runs offline so the zero-network claim holds.

---

## B. Fixes to v2 gaps

| # | Topic | Decision |
|---|---|---|
| 1 | Embedding prefixes | Profile templates (A.1). Eval harness uses the same profiles. |
| 2 | FTS on identifiers | Extra column `search_text` = original tokens + identifier split (camel/snake/Pascal/dotted) lowercased. FTS index on `search_text`. Query gets the same transform. |
| 3 | MCP read-only vs auto-refresh | Wording: "never writes the user's repo; may update `.ken/`". Writers take `.ken/write.lock` (`filelock`). Lock held → MCP serves current index, flags "index updating". Readers never wait. |
| 4 | `reindex` | **v1.** Builds into `.ken/index.new/`, atomic swap on success. |
| 5 | Index location | `.ken/` at project root: `index/`, `meta.json`, `files.json`, `write.lock`, `cache/`, `debug.log`. Global config via `platformdirs` (`~/.config/ken/config.toml`, `%APPDATA%\ken\config.toml`). Per-project `.ken/config.toml`. Offer to add `.ken/` to `.gitignore`. |
| 6 | Schema version | `schema_version` in `meta.json`. Mismatch → "run `ken reindex`". |
| 7 | Token counting | Estimate: chars/3.5 code, chars/4 prose, 15% margin. Chunk cap = min(800, profile.max_input_tokens × 0.8). Optional calibration from Ollama `prompt_eval_count`. |
| 8 | Secrets / junk | Built-in deny list applied before `.gitignore` (`.env*`, `*.pem`, `*.key`, `id_rsa*`, `*.p12`, `*.pfx`, `credentials*`, `secrets.*`, `*.sqlite`, `*.db`). NUL byte in first 8 KB → binary skip. Max file 1 MB (config). Regex key scan (`AKIA…`, `sk-…`, `ghp_…`, `xox[bp]-…`, private key headers) → chunk skipped + warning in `ken status`. Junk skip: lockfiles, `*.min.*`, generated headers, vendored dirs, duplicate chunks (hash). MCP applies identical filters. |
| 9 | Multi-turn chat | Follow-up rewrite to standalone query via LLM; skipped when query looks standalone. Rewritten query shown in UI. |
| 10 | Grounding | System prompt: answer only from context, cite `[n]`, say "not found in the indexed code" otherwise. ken renders citations itself; post-check flags `[n]` that don't exist or whose quoted identifiers aren't in the chunk. |
| 11 | PDF | Parse with **`pypdf`** (BSD; PyMuPDF is AGPL → incompatible with MIT). `page_start`/`page_end`; citations `file.pdf p.12–13`. |
| 12 | Ollama host | `OLLAMA_HOST` env → config `ollama.host` → `http://localhost:11434`. |
| 13 | Hardware | `psutil` RAM; `nvidia-smi` VRAM; Apple Silicon detection. Score ≈ max(VRAM, RAM×0.5) → tier table in config. |
| 14 | Windows | POSIX relative paths in index; CRLF→LF before hashing/chunking; utf-8 then `charset-normalizer` fallback; long-path support. |
| 15 | Delete | `ken clear` **v1** (confirm, removes `.ken/`). |
| 16 | Nested indexes | Nearest `.ken/` upward wins. `ken add` inside an indexed parent warns. |
| 17 | `.ipynb` | **v1.** Code cells → code chunker; markdown cells → prose. Cite by cell number. |
| 18 | Eval reproducibility | Dataset yaml pins `repo_url` + `commit`. Results record ken version, profile, hardware. |
| 19 | Project hygiene | MIT. GitHub Actions matrix (ubuntu/windows/macos × py3.10/3.13). `--debug` → `.ken/debug.log`; query text only with `--debug-queries`. |

---

## C. Quality upgrades (v1)

1. **Contextual chunk headers** — prepend `path · language · parent · signature · relevant imports` to the embedded text (stored text stays the raw chunk).
2. **Small-to-big** — retrieve symbol chunks; send the LLM the enclosing class / file outline + chunk.
3. **Repo map** — compact tree of files + top-level symbols, sent with the first question.
4. **Agentic `ask`** — tool loop (`search`, `find_symbol`, `read_lines`, `grep`), max 6 steps. One-shot fallback for models without tool support.
5. **Reranker (opt-in)** — cross-encoder via `fastembed` on top 30 hybrid results. Default-on only if eval proves gain.
6. **Citation post-check** — see B.10.

v1.1: code graph expansion (call/import edges), API backend, `ken watch`, Matryoshka truncation.

---

## D. Speed upgrades (v1)

1. **Progressive indexing** — phase 1 writes chunks + FTS (search works keyword-only in seconds); phase 2 embeds in batches; `ken status` shows "embedding N%". Search merges whatever vectors exist.
2. **Embedding cache** — `.ken/cache/` keyed by `(profile_hash, chunk_hash)`; survives reindex and branch switches.
3. **Junk skip** — B.8.
4. **Batching** — 32–128 inputs per `/api/embed`, `keep_alive`, 2–4 concurrent requests (configurable).
5. **Overlap** — parse in a process pool while embed batches are in flight.
6. **Priority order** — source → docs → tests/examples; recently modified first.

**Invariant update:** a chunk row may exist with FTS but without a vector *only* while `meta.json.embedding_complete == false`. Deletion always removes both.

---

## E. Commands (v1, final)

`setup`, `add`, `search`, `ask`, `chat`, `mcp`, `status`, `list`, `model` (`list|use|embedder|pull`), `reindex`, `clear`, `eval` (dev).

---

## F. Testing

- **Unit** — fake deterministic embedder + fake LLM; no Ollama needed.
- **Integration** — real Ollama with a tiny embedder (`all-minilm`) and tiny LLM; marked `@pytest.mark.ollama`.
- **Lifecycle** — add → edit → delete → re-add; no orphans; FTS/vector parity.
- **MCP** — MCP SDK client over stdio.
- **TUI** — Textual `pilot` tests.
- **Network-block test** — prove zero outbound calls except the Ollama host.
- Coverage target 80%.

### F.1 Environments (host: Windows 11 Home → no Hyper-V / Sandbox)
| Tool | Use |
|---|---|
| WSL2 Ubuntu 24.04 | Daily Linux runs |
| Docker Desktop (WSL2) | Clean envs: no-git, no-Ollama, py3.10 vs 3.13 |
| VirtualBox + Vagrant | Clean-machine install, 4 GB / 8 GB RAM tiers, clean Windows VM |
| GitHub Actions | macOS arm64 + full matrix |

VMs reach host Ollama via `OLLAMA_HOST=http://<host-ip>:11434`; in-VM Ollama only for setup/hardware scenarios.

### F.2 Scenarios
1. Clean Linux, nothing installed → `ken setup` guides, no crash.
2. 4 GB RAM → small tier. 3. 8 GB RAM → mid tier.
4. No git binary → filesystem mode.
5. Ollama stopped → MCP clear error; `ken_find_symbol` + keyword search still work.
6. Clean Windows → paths, CRLF, `uv tool install`.
7. Claude Code in VM → MCP registration end-to-end.

---

## G. Launch additions

- **Agent-cost benchmark** — Claude Code on 20 tasks with vs without ken: tokens, tool calls, time, success. Headline README number.
- `uvx ken-rag` zero-install try; Claude Code plugin packaging; Cursor deep-link; brew/scoop/winget later.
- Publish eval dataset as its own repo.
- Network-block test cited as privacy proof.
