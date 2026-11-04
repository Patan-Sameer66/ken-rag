# ken-rag — Progress

> Resume: "Read plans/PROGRESS.md, plans/ken-rag-build.md and plans/INTERFACES.md, then continue the current phase."
> Run `git status` first; recover any uncommitted work before new tasks. Update this file in the same commit as every task.

## Current
- **Phase:** P1 done (tag `phase-1-done` on main). P2 running in worktree session `ken-p2-ingest` (branch `claude/p2-ingest-0f71ea`, worktree `.claude/worktrees/p2-ingest-0f71ea`).
- **Last finished task:** P1 verify + review fixes (128 unit tests, live LLM test passes).
- **Next task (resume here, paused 2026-11-05 by user):**
  1. Finish P2 in worktree `.claude/worktrees/p2-ingest-0f71ea` (branch `claude/p2-ingest-0f71ea`, last commit `35f2b1f`). It has **uncommitted edits** in `src/ken/ingest/ignore.py`, `ignore_file.py`, `tests/unit/ingest/test_ingest_ignore.py` from a stopped security-fix turn → inspect diff, run tests, commit or restore.
  2. Rule from user: tag `phase-2-done` once no CRITICAL/HIGH security findings are open; defer MEDIUM/LOW to P12b. No more review rounds.
  3. **User pre-approved merging P2 into main** once tagged (`git merge refs/heads/claude/p2-ingest-0f71ea`; expect PROGRESS.md conflicts only in P2 row/subsection).
  4. Then continue P3a → onward. User priority: build the complete v1 first; real runtime testing later.
  5. Embedder model not pulled yet (`ollama pull nomic-embed-text`) — user will do it or ask before P4.
- **Blockers / notes:** Ollama installed but not running (`ollama serve`). `uv` network calls need `UV_SYSTEM_CERTS=1`. No `gh` CLI (local git only). Docker image `docker/Dockerfile.clean` written but not built yet (built in P12a).

## Waiting on user (HUMAN-GATE)
- —

## Phases
| Phase | Name | Depends | Status | Tag |
|---|---|---|---|---|
| P0 | Scaffold & test harness | — | done | phase-0-done |
| P1 | Model layer + hardware | P0 | done | phase-1-done |
| P2 | Ingest | P0 | todo | |
| P3a | Code chunking | P1, P2 | todo | |
| P3b | Prose, headers, identifiers, secrets | P3a | todo | |
| P4a | Store + sync incremental index | P3b | todo | |
| P4b | Progressive embed, cache, reindex | P4a | todo | |
| P5 | Hybrid search + `ken search` | P4b | todo | |
| P6a | Eval harness | P5 | todo | |
| P6b | Dataset + run + DECISION (gate, HUMAN) | P6a | todo | |
| P7 | `ken mcp` (HUMAN check at end) | P6b | todo | |
| P8 | Context builder + reranker | P6b | todo | |
| P9 | `ken ask` | P8 | todo | |
| P10 | `ken setup` + `ken model` | P6b | todo | |
| P11 | `ken chat` TUI | P9 | todo | |
| P12a | Docker scenarios + network-block | P7, P10, P11 | todo | |
| P12b | Vagrant VMs + security (HUMAN) | P12a | todo | |
| P13a | Agent-cost bench (HUMAN, paid) | P12b | todo | |
| P13b | README + demos | P13a | todo | |
| P13c | Packaging + release | P13b | todo | |

## Phase notes
<!-- one subsection per phase; parallel phases edit only their own subsection -->
### P0
- Layout: `src/ken/{config,errors,paths,log,defaults.toml}`, `cli/app.py` + `cli/commands/<cmd>.py` (stubs exit 1 with planned phase), `models/types.py` (EmbedderProfile, Tier, ModelInfo, HardwareInfo).
- Project root marker is `.ken/meta.json` (not bare `.ken/`) — a foreign `~/.ken` (lancedb + registry.json) exists on this host. **P4a must write `meta.json` on first `ken add`.**
- `main()` forces UTF-8 stdout/stderr (Windows cp1252 broke `—`/`→`).
- `tests/conftest.py` isolates global config and auto-skips `@pytest.mark.ollama` when Ollama is down.
- LanceDB: use `table.create_index("search_text", config=FTS())` (`create_fts_index` deprecated).

### P1 (done, main checkout; P2 ran in parallel worktree session `ken-p2-ingest`)
- Modules: `models/{profiles.toml,profiles.py,tokens.py,ollama.py,embedder.py,cache.py,fastembed_embedder.py,llm.py}`, `setup/hardware.py`.
- Profiles: exact → `:latest` → family lookup; generic fallback; brace-safe `render`; `profile_hash(profile, backend)`.
- Cache: `.ken/cache/embeddings.sqlite`, key `(profile_hash, sha256(embed_text))`; corrupt file auto-rebuilt; queries never cached.
- **Norton/AV crash:** `SSLKEYLOGFILE` (set by Norton to a named pipe) makes `ssl.create_default_context()` abort the process on Windows ("no OPENSSL_Applink"). `OllamaClient` uses `safe_ssl_context()`. **Any future httpx/ssl user (P13 packaging, MCP HTTP) must reuse it.**
- Live test: `qwen2.5:3b` show + stream pass. Embedder live test skipped — **no embedding model pulled locally** (`ollama pull nomic-embed-text` needed before P4/P6).
- Review (python-reviewer) fixed: fastembed strict offline, error wrapping (stream/JSON/sqlite/malformed vectors/tool calls), truncated-stream detection, client ownership/close, `min_num_ctx` moved to config. Deferred: model digest in `profile_hash` (re-pulled same tag keeps old vectors — revisit in P4b), `→` in KenError relies on UTF-8 streams forced in `main()`.

## Decisions log
- 2026-11-04: Spec v3 written (fixes, swappable models, quality + speed upgrades, testing/VMs).
- 2026-11-04: Local-git direct mode; checkpoint = commit per task + `phase-X-done` tag.
- 2026-11-04: PDF via pypdf (license); fastembed downloads explicit-only.
- 2026-11-04 (P0): per-language tree-sitter wheels instead of language-pack (it downloads grammars at runtime).
- 2026-11-04 (P0) LanceDB 0.41 probe: native FTS (`use_tantivy=False`) also matches rows added after index build (flat search on unindexed part) → refresh is perf-only, not correctness; nullable `vector` + `where("vector IS NOT NULL", prefilter=True)` works; `merge_insert("chunk_id")` works; each write adds a version → cleanup needed.
- 2026-11-04 (P0): `uv` needs `UV_SYSTEM_CERTS=1` on this host (TLS interception).

## Change log (plan mutations)
- 2026-11-04 (P1): INTERFACES — `LLMSettings.min_num_ctx`, `OllamaRequestFailed`, `ModelNotPulled(fix=)`, `LLMBackend.num_ctx()`, `options` optional, `profile_hash(backend=)`, embedder `backend`/`close()`.
- 2026-11-04 rev 2: adversarial review applied — split P3/P4/P6/P12/P13; added INTERFACES.md, HUMAN-GATEs, numeric P6 gate, LanceDB FTS refresh/merge_insert, Windows-safe reindex swap, MCP stdout safety, dirty-tree resume step.
