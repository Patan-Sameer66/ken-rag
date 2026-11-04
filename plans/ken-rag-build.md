# Blueprint — ken-rag build plan (rev 2, post adversarial review)

> Objective: build ken-rag v1 as defined by `ken-rag-spec-v2.md` + `ken-rag-spec-v3.md` (v3 overrides v2).
> Mode: **local-git direct mode** (git installed, no `gh`, no remote yet). Checkpoints = commits + tags.
> Interfaces contract: `plans/INTERFACES.md`. Progress: `plans/PROGRESS.md` — always update it.
> Created 2026-11-04. Rev 2 same day (review fixes applied).

---

## 0. How to resume after an API limit / new session

1. Open a new Claude Code session in `E:\s@meer\me\projects\ken-rag`.
2. Say: **"Read plans/PROGRESS.md, plans/ken-rag-build.md and plans/INTERFACES.md, then continue the current phase."** (or `/resume-session`).
3. Agent runs `git status`, `git log --oneline -5`, `git tag -l "phase-*"`.
4. **Uncommitted changes present** (cut-off mid-task): inspect the diff → if tests pass, commit as `wip(pN): <task> (recovered)`; if broken, finish the task or `git restore` it. Never start new work on a dirty tree.
5. Last commit `wip:` → continue the task named in PROGRESS "Next task". Tag `phase-X-done` → start next phase whose deps are all tagged.

**Rules**
- Commit after **every task** (`wip(pN): <task>`), with PROGRESS.md updated in the same commit. Max loss = one task.
- Phase done only when **Verify** passes → `git tag phase-X-done`.
- Never start a phase with untagged dependencies.
- `HUMAN-GATE` steps: agent prepares everything, writes a handoff note in PROGRESS "Waiting on user", stops. User does the step, records the result, then the agent continues.
- `/save-session` before big phases; `/checkpoint` at phase end.

---

## 1. Global invariants (verify after every phase)

- `uv run pytest -q` green; `uv run ruff check .` clean.
- No hardcoded model names, dims, prefixes or `num_ctx` in logic (only `profiles.toml` / config defaults).
- FTS and vector data never point at deleted code: deleting a file removes all its rows.
- Unit tests never need Ollama or network (fakes).
- Writes go only to: project `.ken/`, global config dir, eval cache dir. **Exceptions:** `.gitignore` append (only after user yes), `claude mcp add` (only after user yes).
- **MCP mode: nothing on stdout except protocol.** All logs/progress → stderr or `.ken/debug.log`.
- Files ≤ 400 lines typical, 800 max; functions < 50 lines; frozen dataclasses.

## 2. Toolchain decisions

- Host Python 3.14 → pin `requires-python = ">=3.10,<3.14"`, dev `uv python pin 3.12`. Re-check wheels in P13c, widen if possible.
- **PDF: `pypdf` (BSD)** — PyMuPDF is AGPL, incompatible with MIT. (spec v3 B.11 updated)
- Pin exact versions of `lancedb`, `tree-sitter`, `mcp` in P0; smoke test guards API drift (tree-sitter 0.26 Query/QueryCursor API).
- **Grammars: per-language wheels** (`tree-sitter-python`, `-javascript`, `-typescript`, `-go`, `-rust`, `-java`, `-c`, `-cpp`, `-ruby`, `-php`). `tree-sitter-language-pack` 1.x downloads grammars at runtime → breaks offline claim; rejected (P0, 2026-11-04).
- TLS on this host needs `UV_SYSTEM_CERTS=1` (AV/proxy intercepts HTTPS).
- Windows process pools use `spawn`: tree-sitter parsers built in a worker initializer (not pickled). No process pool inside MCP mode.
- fastembed models download from HuggingFace → only via explicit `ken model pull --onnx <name>`; runtime sets offline mode; network-block test must still pass.

## 3. ECC skills / agents per phase

| Use | Skill / agent |
|---|---|
| Tests first | `tdd-workflow`, `python-testing`, agent `tdd-guide` |
| Python idioms | `python-patterns` |
| Review per phase | agent `python-reviewer`; RAG phases + `ecc:rag-pipeline-reviewer` |
| Security (P2, P7, P12) | `security-review`, agent `security-reviewer` |
| MCP | `mcp-server-patterns` |
| Eval | `eval-harness`, `ecc:benchmark-methodology` |
| Agentic ask | `iterative-retrieval`, `agent-harness-construction` |
| Checkpoint | `checkpoint`, `save-session`, `resume-session` |
| Final | `verification-loop`, `quality-gate` |
| Docker / VMs | `docker-patterns` |
| Release | `ecc:opensource-packager`, `ecc:opensource-sanitizer` |

---

## 4. Dependency graph

```
P0 ─┬─> P1 (models+hardware) ──┐
    └─> P2 (ingest) ───────────┴─> P3a (code chunk) ─> P3b (prose+headers) ─> P4a (store+sync index)
                                                                                   │
     P4b (progressive+cache+reindex) <─────────────────────────────────────────────┘
        │
        └─> P5 (hybrid search) ─> P6a (eval harness) ─> P6b (dataset+run+DECISION) [HUMAN-GATE]
                                                              │
                 ┌────────────────────────────┬───────────────┴──────────────┐
                 ▼                            ▼                              ▼
              P7 (MCP) [HUMAN-GATE]     P8 (context+rerank) ─> P9 (ask) ─> P11 (chat)   P10 (setup/model)
                 └──────────────┬─────────────────────────────────────────────┘
                                ▼
          P12a (docker+netblock) ─> P12b (vagrant+security) [HUMAN-GATE]
                                ▼
          P13a (agent bench) [HUMAN-GATE] ─> P13b (README+demos) ─> P13c (packaging+release)
```
**Parallel-safe:** P1 ∥ P2 and P7 ∥ P8 ∥ P10 — safe because P0 pre-creates all `Settings` fields, error classes, and one file per CLI command (`src/ken/cli/commands/<cmd>.py`); each phase edits only its own command file. PROGRESS.md has one section per phase. Rerank lives behind a flag inside `search()`; P7 consumes `search()` via the INTERFACES contract.

Model tier: **strongest** for P4a, P4b, P5, P6a, P9; **default** for the rest.

---

## P0 — Scaffold & test harness

**Brief:** Empty folder with specs. Create uv project `ken-rag` (import `ken`) with CLI skeleton, full Settings, errors, logging, fakes, CI. No features.

**Tasks**
1. `git init`; `.gitignore` (Python, `.venv`, `.ken/`, `.pytest_cache`); `LICENSE` (MIT); commit specs + plans.
2. `uv init --package`; `uv python pin 3.12`; deps (exact pins): typer, rich, lancedb, pyarrow, httpx, pathspec, platformdirs, filelock, tomli (py<3.11), charset-normalizer, pypdf, tree-sitter, tree-sitter-language-pack, psutil, mcp, textual, pyyaml. Dev: pytest, pytest-cov, pytest-asyncio, ruff, textual-dev. Extra `onnx = ["fastembed"]`.
3. Layout:
   ```
   src/ken/{__init__.py, config.py, errors.py, paths.py, log.py}
   src/ken/cli/{app.py, commands/<one file per command>.py}
   src/ken/{models,setup,ingest,chunk,store,search,answer,mcp,tui,eval}/
   tests/{unit,integration,fixtures}
   ```
4. `config.py`: **all** Settings fields from INTERFACES.md (embedder, llm, ollama.host, batch sizes, concurrency, k, snippet budget, chunk strategy, use_headers, rerank, tiers, max_file_size, debug). Precedence: defaults → global (`platformdirs`) → `.ken/config.toml` → env (`OLLAMA_HOST`).
5. `errors.py`: all error classes from INTERFACES.md with user-facing fix text.
6. `log.py`: global `--debug` / `--debug-queries` options → `.ken/debug.log`; `stdout_safe` mode for MCP (everything to stderr).
7. `paths.py`: `find_project_root(start)` walk-up for `.ken/`.
8. Stub commands from spec v3 §E, one file each.
9. `tests/fakes.py`: `FakeEmbedder` (hash → deterministic vector, configurable dim), `FakeLLM` (scripted tokens / tool calls).
10. Smoke test: tree-sitter parses a Python + TS snippet with pinned API; lancedb creates table + FTS.
11. `.github/workflows/ci.yml`: ubuntu/windows/macos × 3.10/3.13; uv sync, ruff, pytest (no Ollama).
12. `CLAUDE.md` (read specs + INTERFACES, update PROGRESS, commit per task); `docker/Dockerfile.clean`.

**Verify:** `uv run ken --help` lists all commands; `uv run pytest -q` passes (config precedence, root walk-up, smoke tests); ruff clean.
**Exit:** tag `phase-0-done`.

---

## P1 — Model layer + hardware  ·  ∥ P2

**Brief:** Spec v3 §A + B.13. Only this layer talks to Ollama / fastembed.

**Tasks**
1. `models/profiles.toml` (nomic-embed-text, qwen3-embedding:0.6b, embeddinggemma, all-minilm) + `profiles.py`: `EmbedderProfile`, `get_profile()`, generic fallback, `profile_hash()`.
2. `models/embedder.py`: `Embedder` protocol; `OllamaEmbedder` (`/api/embed` batches 32–128, `keep_alive`, 2–4 concurrent, backoff retries, dim probe).
3. `models/fastembed_embedder.py`: optional ONNX embedder (import-guarded; offline at runtime).
4. `models/cache.py`: cache keyed by `(profile_hash, sha256(embed_text))` — **embed_text, not raw text**.
5. `models/llm.py`: `LLMBackend` + `OllamaLLM` (`/api/chat` stream + tools, `/api/show` → context_length), `num_ctx` rule.
6. `models/ollama.py`: health check; `OllamaNotRunning`, `ModelNotPulled` with exact commands.
7. `models/tokens.py`: chars/3.5 code, /4 prose, 15% margin.
8. `setup/hardware.py`: RAM (psutil), VRAM (`nvidia-smi`, timeout), Apple Silicon → `HardwareInfo`; tier pick from config table.

**Verify:** `httpx.MockTransport` tests: batch sizes, retry count, query vs doc template applied, dim probe, missing-model error text; hardware tier tests with mocked values; `@pytest.mark.ollama` smoke with `all-minilm` (skipped if Ollama down).
**Exit:** tag `phase-1-done`. Review: `python-reviewer`.

---

## P2 — Ingest: walk, filter, parse  ·  ∥ P1

**Brief:** Spec v2 §2b v1 + v3 B.8, B.11, B.14, B.17. Output `SourceFile` (INTERFACES.md).

**Tasks**
1. `ingest/git.py`: `git rev-parse` (subprocess, timeout); filesystem fallback when git missing.
2. `ingest/ignore.py`: deny list → nested `.gitignore` (`pathspec`) → `.kenignore` (negation).
3. `ingest/filters.py`: NUL-in-8KB binary, size cap, junk (lockfiles, `*.min.*`, generated headers, vendored dirs).
4. `ingest/secrets.py`: regex key scan → findings.
5. `ingest/read.py`: utf-8 → charset-normalizer, CRLF→LF, hash after normalize.
6. `ingest/parsers/`: txt/md, pdf (pypdf per page), ipynb (cells + language), code (extension map).
7. `ingest/walker.py`: combine; priority order (source → docs → tests; mtime desc).

**Verify:** fixture tests assert exact included/excluded file lists for: nested `.gitignore` + negation, `.env`, `id_rsa`, binary, minified, CRLF, latin-1, pdf (2 pages), ipynb (3 cells), no-git mode (PATH without git). Secret scan test: fixture with `AKIA…` and `-----BEGIN PRIVATE KEY-----` → 2 findings. `security-reviewer` report has no CRITICAL/HIGH open.
**Exit:** tag `phase-2-done`.

---

## P3a — Code chunking

**Depends:** P1, P2. **Brief:** Spec v2 §5.1 (code part). Output `Chunk` (INTERFACES.md).

**Tasks**
1. `chunk/treesitter.py`: queries for py, js, ts, tsx, go, rs, java, c, cpp, rb, php → function/method/class; module-header chunk; merge small adjacent; split huge with signature+docstring header.
2. `chunk/py_ast.py`: `.py` fallback. 3. `chunk/window.py`: line-window fallback, `is_fallback=True`.
4. `chunk/strategy.py`: `ChunkStrategy` = `treesitter | window` (setting), so eval can compare.
5. Size cap = min(800, profile.max_input_tokens × 0.8). Duplicate chunks (same `chunk_hash` within index) skipped.
6. Parser creation in a worker initializer (Windows spawn-safe).

**Verify:** golden tests per language: exact `symbol_name`, `symbol_type`, `parent_symbol`, `line_start/end`. Smoke: chunking `src/ken/` yields 0 fallbacks and every `.py` function appears as a chunk.
**Exit:** tag `phase-3a-done`.

## P3b — Prose chunking, headers, identifiers, secrets

**Depends:** P3a. **Brief:** Spec v2 §5.1 (prose) + v3 B.2, C.1.

**Tasks**
1. `chunk/prose.py`: headers → paragraphs → sentences; 300–800 tokens, 10–15% overlap, no mid-sentence cut; pdf keeps pages, ipynb keeps cells.
2. `chunk/context_header.py`: `embed_text` = header (path · lang · parent · signature · imports) + text; toggled by `use_headers`.
3. `chunk/identifiers.py`: `split_identifiers()` → `search_text`; reused for queries.
4. Secret findings → drop chunk + warning record.

**Verify:** prose tests (no chunk ends mid-sentence; overlap within 10–15%; pdf page numbers preserved); `split_identifiers("getUserToken parse_config a.b.c")` exact output; secret chunk dropped; `rag-pipeline-reviewer` no HIGH open.
**Exit:** tag `phase-3b-done`.

---

## P4a — Store + synchronous incremental index  ·  strongest

**Depends:** P3b. **Brief:** LanceDB in `.ken/`; v3 B.3–B.6, B.15–B.16. All writes live here.

**Tasks**
1. `store/schema.py`: Arrow schema per INTERFACES.md; `meta.json` (`schema_version`, embedder, profile_hash, dim, `embedding_complete`, `active_index` dir name, indexed_at, git commit); `files.json`.
2. `store/db.py`: open/create `.ken/<active_index>/`; schema + embedder checks; FTS index on `search_text`; **FTS refresh after every write batch**; `optimize()` + old-version cleanup at end of each `add`; write lock (`filelock`).
3. `store/indexer.py` (sync): diff new/modified/deleted → delete rows → insert chunks with vectors (embedded inline) → update `files.json`.
4. Vector writes via batched `merge_insert` on `chunk_id`; brute-force vector search until ~10k rows, ANN index after.
5. Commands: `ken add` (nested-index warning, `.gitignore` offer), `ken status`, `ken list`, `ken clear`.

**Verify:** lifecycle tests: add → edit → delete → re-add with assertions `rows(file)==chunks(file)`, FTS hit count == row count, no rows for deleted files; embedder-mismatch refused with message; schema-version mismatch refused; lock contention test (second writer gets `IndexLocked`); version count stays bounded after 10 adds.
**Exit:** tag `phase-4a-done`.

## P4b — Progressive embedding, cache, reindex  ·  strongest

**Depends:** P4a. **Brief:** v3 D.1–D.2, D.5, B.4.

**Tasks**
1. Split indexer into phase 1 (rows + FTS, `vector` null) and phase 2 (embed pending rows in batches with cache → `merge_insert`). `embedding_complete` flag. Search filters `vector IS NOT NULL`.
2. Resume: re-running `ken add` continues pending embeds.
3. Overlap: process pool (spawn-safe) for parse/chunk while embeds in flight; disabled in MCP mode.
4. `ken status` shows "embedding N%".
5. `ken reindex`: build into new `index-<ts>/`, then switch `meta.json.active_index` (atomic file replace); delete old dir later, tolerate Windows `PermissionError` (retry next run).

**Verify:** kill-mid-embed test (simulated exception after batch 2) → re-run completes, no duplicate rows; cache hit test (second reindex makes 0 embed calls); reindex while reader holds table open on Windows CI → succeeds; old dir removed on next run.
**Exit:** tag `phase-4b-done`. Review: `python-reviewer` + `rag-pipeline-reviewer`.

---

## P5 — Hybrid search + `ken search`  ·  strongest

**Depends:** P4b. **Brief:** Spec v2 §4.3, §5.3. `search()` signature in INTERFACES.md.

**Tasks**
1. `search/query.py`: identifier detection → weights.
2. `search/hybrid.py`: vector top-N + FTS top-N; RRF k=60 weighted; exact symbol boost; per-file overlap dedupe; filters lang/path/type; `rerank` param (no-op until P8).
3. Degraded mode (Ollama down → FTS-only, `degraded=True`).
4. `search/explain.py`; `search/symbols.py` (`find_symbol`, no embedding).
5. `cli/commands/search.py`: Rich output, `--json`, `--explain`, filters.

**Verify:** FakeEmbedder ranking tests; `getUserToken` fixture found at rank 1 via FTS; degraded flag test; `--json` validates against schema; p50 latency < 200 ms over 50 queries on this repo index **with FakeEmbedder** (measures search, not Ollama).
**Exit:** tag `phase-5-done`.

---

## P6a — Eval harness  ·  strongest

**Depends:** P5. **Brief:** Spec v2 §5.7 + v3 B.18.

**Tasks**
1. `eval/dataset.py`: yaml schema (`repo_url`, `commit`, questions: text, type, expected file + symbol).
2. `eval/runner.py`: clone into eval cache at pinned commit; index per config; Recall@5/10, MRR, p50 latency, build time, index size; record ken version/profile/hardware (P1 `hardware.py`).
3. `eval/baselines.py`: ripgrep baseline (pure-Python fallback if `rg` missing).
4. Config matrix: embedders × retrieval (vector / fts / hybrid / hybrid+headers) × `ChunkStrategy`.
5. `ken eval` → markdown table in `eval/results/`.

**Verify:** metric functions unit-tested on toy rankings (known Recall/MRR values); 5-question toy dataset on a fixture repo runs end to end with FakeEmbedder.
**Exit:** tag `phase-6a-done`.

## P6b — Dataset + run + DECISION  ·  HUMAN-GATE

**Depends:** P6a.
**Tasks**
1. Agent drafts 30 questions for 1 Python repo (pinned commit) → `eval/datasets/py-<repo>.yaml`. **HUMAN-GATE:** user verifies expected file/symbol for each.
2. Run full matrix (needs Ollama + pulled embedders; may take hours — run in background).
3. Write `eval/DECISION.md`: default embedder, k, chunk size, headers on/off; update `profiles.toml` defaults.

**Gate rule (numeric):** hybrid Recall@5 must beat ripgrep baseline by **≥ 10 points** AND beat vector-only by **≥ 3 points**. Fail → stop, write findings, revise plan before P7+.
**Exit:** tag `phase-6b-done`.

---

## P7 — `ken mcp`  ·  ∥ P8, P10 · HUMAN-GATE at end

**Depends:** P6b. **Brief:** Spec v2 §5.4 + v3 B.3. Edits only `mcp/` and `cli/commands/mcp.py`.

**Tasks**
1. `mcp/server.py`: FastMCP stdio; `ken_search`, `ken_find_symbol`, `ken_status` with agent-oriented descriptions.
2. `log.stdout_safe` enabled at startup; no Rich progress to stdout.
3. Root resolution (walk-up, `--project`).
4. Output: structured + text; snippet budget (~40 lines / 1,500 chars); exact `path:line`.
5. Auto-refresh: ≤20 stale → sync reindex under lock (skip if locked); else stale flag. No process pool.
6. Tool errors: Ollama down (degraded), no index, schema mismatch, index locked.
7. Re-check ignore/secret filters when serving.

**Verify:** MCP SDK client over stdio: all 3 tools; **stdout-cleanliness test** (auto-refresh during call doesn't corrupt protocol); Ollama-down → `ken_find_symbol` works, `ken_search` degraded; stale flag; `security-reviewer` no HIGH open.
**HUMAN-GATE:** user runs `claude mcp add ken -- ken mcp` in a real repo, asks 5 conceptual questions, records in PROGRESS how many times `ken_search` was chosen. Target ≥ 4/5, else iterate descriptions.
**Exit:** tag `phase-7-done`.

---

## P8 — Context builder + reranker  ·  ∥ P7, P10

**Depends:** P6b. Edits `answer/context.py`, `answer/repomap.py`, `search/rerank.py`, rerank branch in `search()`.

**Tasks**
1. `answer/context.py`: small-to-big expansion, token budget from `num_ctx`.
2. `answer/repomap.py`: tree + top-level symbols, budget-capped.
3. `search/rerank.py`: fastembed cross-encoder over top 30 (model via explicit pull, offline at runtime); `rerank` setting + `--rerank` flag.
4. Add rerank configs to eval; append result to DECISION.md; default-on only if Recall@5 gain ≥ 2 points and p50 latency < 500 ms.

**Verify:** property test: context never exceeds budget for random chunk sets; repomap under budget for this repo; rerank test with fake scorer reorders as expected.
**Exit:** tag `phase-8-done`.

---

## P9 — `ken ask` (one-shot + agentic)  ·  strongest

**Depends:** P8. **Brief:** Spec v2 §4.4 + v3 B.10, C.3, C.4, C.6.

**Tasks**
1. `answer/prompt.py`: grounding system prompt, numbered context, **repo map included on first question**.
2. `answer/oneshot.py`: retrieve → context → stream.
3. `answer/agent.py`: tool loop (`search`, `find_symbol`, `read_lines` confined to root + ignore rules, `grep` pure-Python with rg if present), max 6 steps; fallback to one-shot if model lacks tools.
4. `answer/citations.py`: `[n]` → `file:lines symbol`, **pdf `p.X–Y`, ipynb `cell N`**; post-check flags invalid citations.
5. `cli/commands/ask.py`: streaming Rich markdown, citations, first-token latency.

**Verify:** FakeLLM loops: step cap enforced; `read_lines("../../etc/passwd")` rejected; ignored file rejected; invalid `[9]` flagged; pdf/ipynb citation formats. Manual: `ken ask` on this repo with qwen2.5:3b and an 8B model, record results in PROGRESS.
**Exit:** tag `phase-9-done`.

---

## P10 — `ken setup` + `ken model`  ·  ∥ P7, P8

**Depends:** P6b. Edits `setup/wizard.py`, `cli/commands/{setup,model}.py`, no-args handler.

**Tasks**
1. `setup/wizard.py`: intro; Ollama check + OS install command; offer `ollama serve`; pull LLM + embedder (tier from P1 hardware); detect Claude Code / Desktop / Cursor → offer registration (run `claude mcp add` only on yes); snippets for others.
2. `ken model list|use|embedder|pull [--onnx]`; embedder change → reindex prompt.
3. `ken` with no args + no config → setup.

**Verify:** wizard tests with mocked Ollama states (absent / stopped / running, model missing) → never raises; registration command only runs after confirmed prompt (test); `ken model embedder X` sets reindex-required flag.
**Exit:** tag `phase-10-done`.

---

## P11 — `ken chat` TUI

**Depends:** P9. **Brief:** Spec v2 §5.5 + v3 B.9.

**Tasks**
1. Textual app: scrollback, multi-line input, up-arrow history, streaming markdown + syntax highlight, spinner + first-token latency.
2. `/exit`, `/clear`, `/sources`, `/search <q>`.
3. Collapsible citations; follow-up rewrite shown.

**Verify:** `pilot` tests: each slash command; streaming renders N tokens from FakeLLM; up-arrow recalls previous input; follow-up shows rewritten query; first-token latency label present.
**Exit:** tag `phase-11-done`.

---

## P12a — Docker scenarios + network-block

**Depends:** P7, P10, P11.
**Tasks**
1. `docker/`: no-git, no-Ollama, py3.10, py3.13 images; `scripts/run-docker-scenarios.sh`.
2. Network-block test: only Ollama host reachable; full `add`/`search`/`ask` flow passes.
3. Coverage report.

**Verify:** all docker scenarios PASS (script exit 0); network-block test PASS; coverage ≥ 80%.
**Exit:** tag `phase-12a-done`.

## P12b — Vagrant VMs + security pass  ·  HUMAN-GATE

**Depends:** P12a.
**Tasks**
1. `vagrant/Vagrantfile`: ubuntu-4gb, ubuntu-8gb, windows-11; install uv + ken from local wheel; `OLLAMA_HOST` → host.
2. **HUMAN-GATE:** user runs `vagrant up` (VirtualBox installed), executes spec v3 F.2 scenarios 1–7 using `plans/VM-CHECKLIST.md`, records PASS/FAIL in `plans/VM-RESULTS.md`.
3. Full `security-review`; `verification-loop`.

**Verify:** VM-RESULTS.md shows 7/7 PASS; security report no CRITICAL/HIGH open.
**Exit:** tag `phase-12b-done`.

---

## P13a — Agent-cost benchmark  ·  HUMAN-GATE (paid API usage)

**Tasks:** agent writes 20 tasks + scoring script; **user** runs Claude Code with vs without ken; script computes tokens, tool calls, time, success → `eval/AGENT-BENCH.md`. Also run the full eval on 3 repos (add TS + Go datasets).
**Verify:** AGENT-BENCH.md has all 20 rows × 2 conditions; eval tables for 3 repos exist.
**Exit:** tag `phase-13a-done`.

## P13b — README + demos

**Tasks:** README (pitch → GIF → 2-line install → Claude Code one-liner → benchmark tables → honest comparison); asciinema demos per spec v2 §10.
**Verify:** README contains every number from DECISION.md / AGENT-BENCH.md (no unbacked claims); demos render.
**Exit:** tag `phase-13b-done`.

## P13c — Packaging + release

**Tasks:** re-check py3.14 wheels → widen pin if OK; build wheel; `uvx --from dist/*.whl ken --help` in clean Docker; Claude Code plugin bundle; Cursor deep link; publish eval dataset as its own repo; `opensource-sanitizer` pass; launch checklist.
**Verify:** clean-container `uvx` install + `ken --help` + `ken add` on fixture passes; sanitizer PASS.
**Exit:** tag `v1.0.0`.

---

## Plan mutation protocol

- **Split:** add `PNx` sections + PROGRESS rows; note reason in Change log.
- **Defer:** mark `DEFERRED (reason, date)` in PROGRESS; move to v1.1.
- **Gate fail (P6b):** stop; findings in DECISION.md; revise P7+ before continuing.
- Every mutation recorded in PROGRESS "Change log".
