# ken-rag — Progress

> Resume: "Read plans/PROGRESS.md, plans/ken-rag-build.md and plans/INTERFACES.md, then continue the current phase."
> Run `git status` first; recover any uncommitted work before new tasks. Update this file in the same commit as every task.

## Current
- **Phase:** P0-P13c built. Post-build checks + release decisions in `plans/LAUNCH-CHECKLIST.md`; `v1.0.0` not tagged yet.
- **Last finished task (2026-11-24):** moved to a new Linux host (setup below); checklist §1 P6b + P8.4 done -> `eval/DECISION.md` (default stays `nomic-embed-text`, user decision; rerank off); README numbers updated; code review (ECC code-reviewer + python-reviewer) findings fixed (see "Review 2026-11-24"); functional smoke on real Ollama passed (add/status/list/search/--json/incremental add/reindex/clear/MCP stdio incl. auto-refresh; secret file refused).
- **Next task:** user verifies `eval/datasets/ken-self.yaml` expectations -> tag `phase-6b-done`. Then checklist §2 (P7 HUMAN-GATE: `claude mcp add ken -- ken mcp`, 5 questions), TS/Go datasets, §3 (Docker/VMs; Docker not installed on this host), §4 release decisions.
- **Blockers / notes:** no Docker, `gh`, GPU on this host. Chat models not pulled (tested in VMs, user decision).

## Host (since 2026-11-24)
Ubuntu on AWS, 8 CPU, 15 GB, no GPU. Installed: uv (`~/.local/bin`), Ollama 0.40.18 (systemd service), embedders `nomic-embed-text` + `qwen3-embedding:0.6b`, onnx extra + `BAAI/bge-reranker-base`. ECC (everything-claude-code) Claude Code plugin installed at project scope (`claude plugin install ecc@ecc --scope project`). Fresh-machine steps remain in `scripts/setup-new-machine.sh`.

## Review 2026-11-24 (ECC agents)
Fixed (each with a regression test that fails on the old code):
- HIGH eval dataset values (`name`, `commit`, `repo_url`) reached cache paths/`rmtree` and git argv unvalidated -> strict patterns in `eval/dataset.py`; eval git calls use the `ingest/git.py` hardening (`_SAFE_CONFIG`, env, no stdin).
- MEDIUM `ken ask` one-shot context skipped the serve-time guard -> results + repo map filtered by `ServeGuard`.
- MEDIUM MCP `_lock` held across `embed_query` (cold model = minutes) and status scans -> query embedded outside the lock; git/stale scans outside the lock.
- MEDIUM long-running `ken mcp` kept old settings/embedder after `ken model embedder` + `ken reindex` -> settings reload + embedder dropped on index switch.
- MEDIUM MCP auto-refresh embedded the whole pending backlog under the write lock -> `index_folder(..., embed_limit=)` (MCP: `max_files * REFRESH_ROWS_PER_FILE`).
- MEDIUM embedding cache: a locked/unopenable DB (`OperationalError`) was treated as corrupt and deleted -> only real corruption rebuilds.
- LOW vector-query Lance errors failed the search -> keyword fallback with a note; invalid embeddings (empty/malformed/dim change) no longer split-retried; UTF-8 decoding for eval git + nvidia-smi output; dataset `assert` -> `KenError`; one CLI test was wrap-width fragile on long temp paths.
Open (LOW, not fixed): ServeGuard scans the trimmed snippet (secret cut at the boundary); `ken clear` also deletes a hand-written `.ken/config.toml`; torn read of `index.directory` during a reindex switch (noisy stale count only); eval repo cache rmtree on read-only files; `OllamaClient.stream()` relies on callers closing.

## Waiting on user (HUMAN-GATE)
- P7 (deferred, do after the build): in a real indexed repo run `claude mcp add ken -- ken mcp`, ask Claude Code 5 conceptual questions (e.g. 'where is X handled'), record here how many times it chose `ken_search` (target >= 4/5; else iterate `src/ken/mcp/descriptions.py`). Needs an embedder pulled (`ollama pull nomic-embed-text`) + `ken add .`, otherwise ken_search runs keyword-only. (Tagged early on user instruction; iterate descriptions if < 4/5.)
- P6b: verify `eval/datasets/ken-self.yaml` expectations; pull embedders; run the full eval (commands in P6b notes). Build continues meanwhile (user: complete build first, runtime testing later).

## Phases
| Phase | Name | Depends | Status | Tag |
|---|---|---|---|---|
| P0 | Scaffold & test harness | — | done | phase-0-done |
| P1 | Model layer + hardware | P0 | done | phase-1-done |
| P2 | Ingest | P0 | done | phase-2-done |
| P3a | Code chunking | P1, P2 | done | phase-3a-done |
| P3b | Prose, headers, identifiers, secrets | P3a | done | phase-3b-done |
| P4a | Store + sync incremental index | P3b | done | phase-4a-done |
| P4b | Progressive embed, cache, reindex | P4a | done | phase-4b-done |
| P5 | Hybrid search + `ken search` | P4b | done | phase-5-done |
| P6a | Eval harness | P5 | done | phase-6a-done |
| P6b | Dataset + run + DECISION (gate, HUMAN) | P6a | waiting on user (deferred) | |
| P7 | `ken mcp` (HUMAN check at end) | P6b | done (HUMAN-GATE deferred to post-build checks) | phase-7-done |
| P8 | Context builder + reranker | P6b | done (rerank decision deferred to P6b run) | phase-8-done |
| P9 | `ken ask` | P8 | done (manual model check pending) | phase-9-done |
| P10 | `ken setup` + `ken model` | P6b | done | phase-10-done |
| P11 | `ken chat` TUI | P9 | done (manual model check pending) | phase-11-done |
| P12a | Docker scenarios + network-block | P7, P10, P11 | done (docker run deferred: no Docker on host) | phase-12a-done |
| P12b | Vagrant VMs + security (HUMAN) | P12a | done (VM runs deferred) | phase-12b-done |
| P13a | Agent-cost bench (HUMAN, paid) | P12b | done (paid runs + TS/Go eval datasets deferred) | phase-13a-done |
| P13b | README + demos | P13a | done (GIF recording deferred) | phase-13b-done |
| P13c | Packaging + release | P13b | built (release steps pending user decisions) | |

## Phase notes
<!-- one subsection per phase; parallel phases edit only their own subsection -->
### P0
- Layout: `src/ken/{config,errors,paths,log,defaults.toml}`, `cli/app.py` + `cli/commands/<cmd>.py` (stubs exit 1 with planned phase), `models/types.py` (EmbedderProfile, Tier, ModelInfo, HardwareInfo).
- Project root marker is `.ken/meta.json` (not bare `.ken/`) — a foreign `~/.ken` (lancedb + registry.json) exists on this host. **P4a must write `meta.json` on first `ken add`.**
- `main()` forces UTF-8 stdout/stderr (Windows cp1252 broke `—`/`→`).
- `tests/conftest.py` isolates global config and auto-skips `@pytest.mark.ollama` when Ollama is down.
- LanceDB: use `table.create_index("search_text", config=FTS())` (`create_fts_index` deprecated).
### P2
- [x] P2.1 `ingest/types.py` (`SourceFile`) + `ingest/git.py` (`repo_info()` → `GitInfo`; `shutil.which` + `rev-parse`, 5 s timeout, any failure → plain-folder mode).
- Host quirk: `C:/Users/patan` is itself a git repo, so temp dirs look like repos. Ingest tests set `GIT_CEILING_DIRECTORIES` (autouse fixture in `tests/unit/ingest/conftest.py`).
- [x] P2.2 `ingest/ignore.py`: `IgnoreRules.for_root(root, extra_deny, toplevel)` + immutable `.enter(rel_dir)`. Order: deny list (absolute, case-insensitive, kenignore cannot override) → `.kenignore` verdict → nested `.gitignore` (+ `.git/info/exclude`, ancestor gitignores up to git toplevel; deeper file wins) → junk dirs. `.kenignore` `!` can rescue gitignored/junk paths.
- [x] P2.3 `ingest/filters.py`: NUL in first 8 KB, size cap, lockfiles, `*.min.*`/`*.map`, generated marker in first 5 lines, junk dir names.
- [x] P2.4 `ingest/secrets.py`: `scan_secrets(text) -> tuple[SecretFinding(kind, line, start, end)]` (no secret value stored). Kinds: aws_access_key, private_key, github_token, slack_token, anthropic_key, stripe_key, openai_key, google_api_key. Bounded quantifiers (linear). Walker does NOT drop files on findings; P3b drops overlapping chunks + records warning.
- [x] P2.5 `ingest/read.py`: utf-8-sig / utf-16 BOM → charset-normalizer (biased to cp1252/latin-1 on near-ties: it misreads short French latin-1 as cp775) → CRLF/CR→LF; `content_hash` = sha256(normalized text); `os_path()` adds `\?\` for long Windows paths.
- [x] P2.6 `ingest/parsers/`: `detect(rel) -> (kind, language)|None` (`languages.py`, only listed types indexed; no TOML/YAML/JSON in v1 so P3a smoke on `src/ken/` sees no config files), `parse(rel, bytes) -> Parsed` raising `ParseError`. pdf: pypdf per page, pages joined by blank line, `(page, start, end_excl)`. ipynb: outputs dropped, cells keep notebook numbering, **marker line `# %% [markdown]` / `# %% [code]` before each cell** so P3b can route cells (contract tuple has no kind) — clarifying note added to INTERFACES.md Ingest (types unchanged). Fixtures: `two_pages.pdf` (+ `make_pdf.py` generator), `three_cells.ipynb`.
- [x] P2.7 `ingest/walker.py`: `walk(root, settings, on_skip=None)` (extra optional callback; reasons: denied, ignored, junk, unsupported, too large, binary, generated, empty, parse error, unreadable, symlink dir, symlink outside root). Skipped dirs reported once as `dir/`. Symlinked dirs/junctions never entered; file symlinks only if target inside root. Size re-checked while reading. Generated-marker skip applies to code only. Empty files (e.g. bare `__init__.py`) skipped. Priority: code → docs → tests/examples (dir names + `test_*`, `*_test`, `.spec`/`.test`), mtime desc, then path.
- Deviation from spec B.8 literal: `secrets.*` / `credentials*` deny only non-code files (smoke run on this repo dropped `src/ken/ingest/secrets.py`); code is still regex-scanned (P3b drops chunks). PDFs share the 1 MB `max_file_bytes` cap (config).
- Verify fixture tree is built at test time (`tests/unit/ingest/ingest_tree.py`): committed `.gitignore`s would apply to this repo, `.gitattributes eol=lf` would rewrite CRLF/latin-1 bytes, and `.env`/`id_rsa` would trip scanners. Smoke: walking this repo = 61 files in 0.3 s.
- Addendum (from coordinating session): `.ken/`, `.git/`, `.hg/`, `.svn/` always skipped at any depth via the absolute deny layer; `.kenignore`/`.gitignore` negation cannot re-include them (test `test_ken_and_vcs_dirs_always_skipped_even_with_kenignore_negation`).
- Security review #1 (security-reviewer agent) → 3 HIGH, 5 MEDIUM, 4 LOW. Fixed: HIGH ReDoS via repo `.gitignore` (pathspec backtracking; new `ingest/ignore_file.py`: ≤64 KB, ≤2000 lines, ≤512 chars/line, ≤3 `**` per line, ≤2 `*` per segment, symlinked ignore files skipped); HIGH junction escape on py<3.12 (every dir realpath-checked inside root); HIGH deep-JSON notebook `RecursionError` aborting walk (parse() maps RecursionError/MemoryError/ValueError/TypeError → ParseError; walker catches any parser exception as a reported skip). MEDIUM: all file symlinks skipped (in-root link to `.env` bypassed deny); name-deny exemption limited to general-purpose languages (secrets.sh/.ps1/.sql denied); private-key finding spans body to END marker (or 16 KB) via bounded search (quadratic regex found + fixed); PDF caps 2000 pages / 5 M chars; charset detection on 64 KB sample. LOW: S_ISREG check + `O_NOFOLLOW|O_NONBLOCK` open + fstat; git stdout decoded as UTF-8 (non-ASCII toplevel was mojibake on Windows), `core.fsmonitor=false`, `GIT_OPTIONAL_LOCKS=0`; extra_deny `!` negations rejected; added gitlab/npm/hf/xapp/sendgrid formats, trailing `\b` → `(?![A-Za-z0-9])`. Not done: PDF wall-clock timeout (needs worker process — revisit with P3a process pool), JWT / `password=` heuristics (too noisy).
- Security review #2 (verification): items 2–12 verified; HIGH ReDoS bypass reopened (`"**/" + "*a*/"*8 + "**"` passed per-segment caps, 80 s/match). Fixed: also ≤6 `*` per line and ≤4 wildcard-bearing segments per line (exhaustive probe of all patterns within caps: worst ~4 ms on 40-deep paths). Remaining open, all ≤ MEDIUM: PDF wall-clock timeout; git repo-local config not neutralised beyond fsmonitor (LOW); extra_deny lowercasing alters `[A-Z]` classes (LOW); tokens > 255 chars only partly spanned (LOW).
- Security review #3 (focused, interrupted by pause): found `*a*/*a*/*a*/` (L^3 on 255-char names). Fixed in `c1646f8`: ≤1 multi-star segment per line + per-ignore-file 2 s cumulative match budget (`BudgetedSpec`; disabling only re-includes repo files, built-in deny list never budgeted). No CRITICAL/HIGH open → tagged per user rule. **Deferred to P12b security pass:** PDF wall-clock timeout, git repo-local config neutralisation, extra_deny `[A-Z]` lowercasing, >255-char token spans.

### P13 (built; paid/recorded/release steps deferred -> `plans/LAUNCH-CHECKLIST.md`)
- P13a: `eval/agent-bench/tasks.yaml` (20 conceptual tasks on ken-self, pinned commit, success = answer names the expected file), `src/ken/eval/agent_bench.py` (commands, stream-json parsing, scoring, report), `scripts/agent_bench.py` (exports clean copies without plans/eval/CLAUDE.md, indexes the with-ken copy, `--dry-run`, paid-run confirmation). TS + Go eval datasets not written (need the repos).
- P13b: README rewritten with measured numbers only (keyword-only eval vs grep-style baseline; real-embedder + agent numbers marked "not measured"); `docs/demos/search.tape` (VHS) + agent-demo notes; recording deferred.
- P13c: Claude Code plugin `plugins/ken/` (`.mcp.json` + `ken-search` skill) + `.claude-plugin/marketplace.json` (both pass `claude plugin validate`); Cursor deep link in README; Python 3.14 supported (`<3.15`; full suite passes on 3.14.9, lock gained 3.14 wheels only); sanitizer PASS WITH WARNINGS (decisions in the checklist: author email in history, local paths/host notes in plans/ + CLAUDE.md, ship plans/specs or not, stray branches). Not done: eval-dataset repo (no `gh`), `uvx` clean-container check (no Docker), version bump + `v1.0.0` tag + PyPI.

### P12b (done; VM runs deferred)
- `vagrant/Vagrantfile` (ubuntu-4gb, ubuntu-8gb with no git; windows-11; installs ken from `dist/*.whl` via uv; `OLLAMA_HOST=http://10.0.2.2:11434`), `plans/VM-CHECKLIST.md` (spec v3 F.2 scenarios 1-7, step by step; note a "4 GB" VM reports ~3.8 GB -> tiny tier), `plans/VM-RESULTS.md` (all pending). Wheel build verified (108 files, defaults.toml + profiles.toml included).
- Full security pass (security-reviewer) -> 0 CRITICAL, 2 HIGH, 5 MEDIUM, 9 LOW. **Fixed:**
  - H1 untrusted repo `.ken/`: project `.ken/config.toml` can no longer set a non-loopback `[ollama].host` (ignored + stderr warning; global config / OLLAMA_HOST still may); `meta.active_index` must match `index[A-Za-z0-9_-]{0,64}` (no `../..`); `ken clear` refuses a symlink/junction `.ken`.
  - H2 Windows cwd executable hijack: new `ken/sysexec.find_executable` (sets `NoDefaultCurrentDirectoryInExePath`, searches PATH minus the cwd, absolute paths only) used for git, rg, ollama, claude; all exec calls use the resolved path.
  - M2 `httpx.Client(trust_env=False)` (no env/registry proxy for Ollama traffic). M3 Rich-escaped paths/warnings/notes/queries in status, list, search, add. L8 git hardening: `core.hooksPath=<devnull>`, `core.pager=cat`, `protocol.ext.allow=never`, `GIT_CONFIG_NOSYSTEM=1`, dropped GIT_DIR/GIT_WORK_TREE/GIT_EXTERNAL_DIFF/GIT_CONFIG_PARAMETERS/GIT_EXEC_PATH.
  - Regressions: `tests/unit/test_security_pass.py` (15 tests).
- **Open (no CRITICAL/HIGH/MEDIUM):** L1 extra_deny `[^A-Z]` lowercasing; L2 FTS debug log may echo query text; L3 `ken_status` absolute root; L4 guard scans trimmed snippet; L5 deleted files served until refresh; L6 eval `git` option injection via dataset; L7 TOML writer leaves DEL raw; L9 no file-count cap. Candidates for a hardening pass before P13c release.
- MEDIUM fixes (parallel worktree agent, merged `646f4d9`): **M5** (`0e76ef3`) open-ended token patterns cover whole tokens (>255 chars were missed); new `aws_secret_key` (keyword-anchored), `generic_secret` (quoted 8+ chars, >= 3.0 bits/char entropy, 2+ classes, placeholders/URLs ignored, separate pass) and `jwt` detectors; one regex per kind, literal prefix first -> 1 MB adversarial scan ~0.1-0.3 s; deny list adds `.git-credentials`, `*.ppk`, `.dockercfg`, `.docker/config.json`, `kubeconfig`, `*.kubeconfig`, `.kube/config`, `.aws/credentials`, `*.asc`. **M4** (`c40f82f`) MCP auto-refresh under a separate non-blocking `_refresh_lock`; concurrent calls answer from the current index with `index_updating=true`; refresh writes through its own `Index`. **M1** (`7c52d43`) pypdf in a reusable spawn-context child (`ingest/parsers/isolated.py`, 20 s timeout, killed/replaced on timeout or crash, recycled every 50 jobs, child stdout/stderr -> devnull); timeout/crash -> ParseError skip; `extract_text` stops mid-page at MAX_TEXT_CHARS.
- Still open after M1: no hard RAM cap on the PDF child (would need a Job Object / RLIMIT_AS); real `ken add` with PDFs not run (no Ollama).

### P12a (done; Docker run deferred)
- `docker/Dockerfile.test` (ARG PY; deps at build time, `pytest` at run time under `--network none`, no git/Ollama in the image -> git tests auto-skip), `docker/Dockerfile.clean` (ARG PY; wheel via `uv tool install`, no git/Ollama), `docker/scenarios/clean.sh` (version/help, `setup --yes` without Ollama, config written, status/search without index, `add` without Ollama -> clear error, `model list` offline; fails on any traceback), `scripts/run-docker-scenarios.sh` (test-3.10, test-3.13, clean-3.12; exit 0 only if all PASS).
- Network-block: `tests/integration/test_network_block.py` + `tests/fake_ollama.py` (stdlib HTTP stand-in for Ollama on 127.0.0.1). Socket connect/connect_ex/getaddrinfo guard allows only the fake Ollama port; full `add`/`status`/`search`/`model use`/`ask --one-shot`/`ask` (tool-less fallback)/`model list` flow -> 0 blocked. Under Docker `--network none` it also covers native code (LanceDB) that bypasses Python sockets.
- Coverage **91%** (target 80%); lowest: `cli/commands/chat.py` 36% (UI launch), `setup.py` 57%, `baselines.py` 66%.
- Host check done instead of Docker: shell syntax (`bash -n`/`sh -n`) + the clean.sh CLI expectations against an unreachable Ollama (exit codes + messages match, no traceback). **Post-build:** install Docker Desktop (WSL2) and run `scripts/run-docker-scenarios.sh`.

### P11 (done; manual model check pending)
- `tui/session.py` (`ChatSession`: `needs_rewrite` heuristic -> LLM follow-up rewrite to a standalone query (skipped for standalone questions, spec v3 B.9); `ask` = one-shot `prepare` with repo map on the first turn only + streamed answer + citation check; `search` for /search). `tui/app.py` (`ChatApp`: scrollback, `ChatInput` multi-line TextArea - Enter sends, Shift+Enter/Ctrl+N newline, Up/Down history on first/last line; answer in a thread worker, markdown re-rendered <= ~12x/s; spinner until first token; "first token N ms · total S s"; "↳ searching for: <rewrite>"; collapsible Sources; citation warnings; /exit /clear /sources /search /help; Ctrl+L clear). All text widgets `markup=False` (answers contain `[n]`).
- Gotcha: TextArea already has `.history` (undo stack) -> input history is `ChatInput.sent`.
- `ken chat` calls `llm.info()` before opening the UI (Ollama down / model missing fails in the terminal, not inside the TUI). Chat uses the one-shot path (streams); agentic tool loop stays in `ken ask`.
- Pilot tests (`tests/unit/tui/test_chat.py`, FakeLLM): streaming N tokens, latency label, collapsible sources, follow-up rewrite shown, standalone not rewritten, up/down history, every slash command.
- Review (python-reviewer) -> 0 CRITICAL, 3 HIGH, 8 MEDIUM, fixed: worker catches every exception (busy never sticks; partial answer kept); quitting (/exit, Ctrl+Q) sets `closing` -> next token raises `_Cancelled`, generator closed (HTTP stream released), late UI updates dropped; quit is a priority **Ctrl+Q** (TextArea owns Ctrl+C = copy); text sent while busy stays in the input; Ctrl+J also inserts a newline; answer Markdown `open_links=False` (LLM/indexed-content links never open); rewrite prompt wraps history in `<history>` marked untrusted, strips `<think>` blocks; heuristic: referring words (it/that/they...) or <= 3 words without an identifier -> rewrite, identifier questions stand alone; latency measured after the rewrite (rewrite time shown separately); Up stashes the draft, Down restores it; `ken chat` cleanup via ExitStack. Regression tests in `tests/unit/tui/test_chat_robustness.py`. **Open (LOW):** full Markdown re-render per update (O(n^2) on very long answers; throttled to ~12/s); multi-line paste on terminals without bracketed paste submits at the first newline; chat answers see only the rewritten question (no conversation history in the answer prompt, by design).
- **Manual check pending:** `ken chat` with a real model (typing feel, Windows Terminal key handling).

### P9 (done; manual model check pending)
- `answer/prompt.py` (grounded + agent system prompts, `plan_budget`: answer reserve, system+question, repo map 15% on first question, rest context), `answer/oneshot.py` (`prepare` -> search k=8 -> `build_context` -> messages; `stream_answer`), `answer/agent.py` (`run_agent`, MAX_STEPS=6, <=3 calls/turn, cap -> `final_messages` + FINAL_NUDGE streamed without tools), `answer/tools.py` (`ToolBox`: search, find_symbol, read_lines, grep), `answer/citations.py` (`Source`, `check` -> invalid `[n]`, unverified backticked identifiers, uncited), `cli/commands/ask.py` (Rich Live markdown, first-token latency, sources list, warnings).
- **Tool confinement by construction:** read_lines/grep serve the INDEXED text only (`FileView` over LanceDB rows), never disk: `..`, absolute, drive paths rejected; path must be in files.json AND pass the serve-time `ServeGuard`; secret scan on read output. grep = literal case-insensitive LIKE over chunk text (no regex -> no ReDoS; no ripgrep needed).
- `SearchResult.page_end` added -> pdf citations `doc.pdf p.12–13`; notebooks `nb.ipynb cell 4 (lines a-b)`.
- Model without tools (`/api/show` capabilities) -> one-shot automatically.
- Review (python-reviewer) -> 0 CRITICAL, 2 HIGH, 8 MEDIUM, all fixed: agent conversation now capped to (num_ctx - reserve) x 0.9 (each tool result gets its share of the free tokens; < 400 free -> stop and answer), `plan_budget` gets the same 10% estimate margin; grep re-scans every line for secrets, filters `path_prefix` in SQL before the row limit, never aborts on DB errors; citation parsing ignores code blocks, inline code, `arr[1]`, links `[1](url)` and `[0]`, expands `[1, 3-5]`, word-boundary identifier check; a "not found" answer is not flagged uncited; sources register the capped body (= what the model saw), dedup includes body; read_lines refuses PDFs (cite pages via search), grep labels PDF hits "text lines"; malformed `_raw` args get a hint; tools catch every exception; empty model answer -> final nudge; >3 calls per turn are reported; streaming is throttled + transient with one final Markdown print, partial answer printed if the stream breaks; no embedder leak if `create_llm` fails.
- **Manual check pending (needs Ollama + models):** `ken ask` on this repo with qwen2.5:3b and an 8B model; record answer quality/latency here.

### P10 (done)
- `setup/wizard.py`: `Wizard(settings, WizardDeps, console, config_path).run() -> SetupReport`; every side effect injected (confirm, Ollama client, which, run, start_ollama, hardware, clients, sleep). Each step wrapped: KenError/any Exception -> listed problem, never raises. Ollama: running / installed-not-running (offer detached `ollama serve`, poll 15 s) / missing (OS install hint). Pulls tier LLM + Ollama embedder only on yes. Writes `[llm].model` (resolved tier) to the global config, which marks setup as done.
- MCP clients (`setup/clients.py`): Claude Code via `which claude` -> confirm (default **no**, `sensitive=True`) -> `claude mcp add ken -- ken mcp` (resolved via `which`, Windows .cmd shim). Claude Desktop (`%APPDATA%/Claude`, `~/Library/Application Support/Claude`, `~/.config/Claude`) / Cursor (`~/.cursor`) -> JSON snippet only, their configs are never edited. `--yes` accepts downloads + starting Ollama but **never** registration.
- `setup/config_write.py`: no-dep TOML emitter + atomic `update_config` (merge; comments not preserved). Round-trips `defaults.toml`. Writers call `ken.config.global_config_path()` (tests patch that one).
- `ken model list|use|embedder|pull [--onnx]` (`--project` writes `.ken/config.toml`). `embedder` -> `Meta.reindex_required=True` when the index's profile hash no longer matches (+ "Reindex now?" on a TTY); a reindex creates fresh meta (False). Shown by `ken model list` and `ken status`. `pull --onnx` routes rerankers (`rerank` in name or == `[search].rerank_model`) to `download_reranker`, else fastembed embedder.
- `ken` with no args + no global config + TTY -> wizard; else help.
- Review (python-reviewer) -> 0 CRITICAL, 2 HIGH, 5 MEDIUM, all fixed except #6 partly: "Reindex now?" crashed (`ctx.invoke` on a plain fn) -> direct call + test; wizard pulls used the 5 s probe client -> separate `pull_client` (configured `timeout_s`); backend-only switch now flags reindex; project config overriding a global write is reported; `ollama serve` launch failure -> "stopped"; one failed pull no longer skips the next; prompts/problems/model names Rich-escaped; only an available LLM is pinned; no-op setup no longer rewrites the user's config. **Open:** `claude mcp add` uses Claude Code's default (local) scope -- prompt now names the folder it applies to; switch to `-s user` is a product decision for the user. LOW open: config read-merge-write not locked; emitter rejects datetimes / nested tables inside arrays (not used by ken's schema); Ctrl-C during prompts not caught; `reindex_required` stays set after switching back until a reindex (documented).

### P8 (done)
- `answer/context.py`: pure `pack()` (greedy rank order; chunk full -> line-truncated (>= 3 lines) -> dropped; outlines added in a 2nd pass only if they fit; contained duplicates skipped) + `build_context()` (small-to-big: body = full chunk lines from indexed rows, never re-read from disk; outline = parent class members or file top-level defs, `→` marks the hit). Budget check = conservative `estimate_tokens(..., "code")` on the joined render. Property test: 400 seeded random cases (no hypothesis dep).
- `answer/repomap.py`: levels 12 syms/file -> 4 -> 4 for source only -> none -> priority-ranked file subset + "… N more files". Under budget for this repo at 0..100k tokens.
- `search/rerank.py`: fastembed `TextCrossEncoder`, strictly offline load, process-wide cache per model; `search(rerank=..., reranker=...)`. fastembed is NOT installed here (optional extra) -> only fake-scorer tests.
- Eval: `ken eval --rerank on,off` (hybrid only). **P8.4 decision (default-on only if R@5 +2 pts and p50 < 500 ms) deferred to the P6b run** (needs embedder + `ken model pull --onnx BAAI/bge-reranker-base`, which P10 adds). `rerank` stays off.
- RAG review (ecc:rag-pipeline-reviewer) -> 0 CRITICAL, 2 HIGH, 6 MEDIUM, all fixed except one: rerank scores no longer mix scales with the RRF tail (head = 1 + sigmoid(logit)), `SearchResponse.reranked` flag + eval refuses to report a rerank row that did not rerank; PDF results expand too; chunk text split capped at its line count; outline window always includes the hit; merged "a, b, c" symbols split in outline/repo map; failed reranker load cached; truncated blocks cite the lines actually sent; repo map sorted (dir, name). **Deferred (P13 perf):** repo map scans all rows per call (cache by meta stamp / persist per-file symbols). LOW open: <=3-line or single huge-line chunks are dropped rather than char-cut; contained duplicates skipped even when the container got truncated.

### P7 (done; HUMAN-GATE deferred)
- **mcp 2.3.0: FastMCP renamed `MCPServer` (`mcp.server.mcpserver`)**; `ToolError` -> `is_error` result; sync tools run in worker threads (service serializes with a lock). SDK stdio transport already diverts fd 1 to stderr while serving.
- Modules: `mcp/service.py` (SDK-free tool logic, `KenService`), `mcp/server.py` (`build_server`, `serve`), `mcp/freshness.py` (mtime scan via new `ingest.walker.scan`; <= `auto_refresh_max_files` stale -> `index_folder` under `write_lock(timeout 0)`; locked -> serve + "index updating"), `mcp/guard.py` (serve-time re-check of ignore/deny rules + secret scan on snippets; withheld count noted), `mcp/render.py`, `mcp/descriptions.py` (agent-facing wording).
- Index opened lazily and re-resolved every call (server started before `ken add .` recovers); `reopen_if_switched()` before every call. Embedder mismatch -> keyword-only + `ken reindex` note, no auto-refresh (would write wrong vector space). Stale scan throttled to 1 per 2 s.
- Indexer change: unchanged-content files with a new mtime get their files.json mtime refreshed (otherwise touched files stay "stale" forever).
- Security review (security-reviewer): 0 CRITICAL/HIGH, 4 MEDIUM, 5 LOW. Fixed: auto-refresh re-checks reindex switch inside the lock; refresh/stale errors returned as fixed strings (details only in debug log, no absolute paths); `lang`/`path_glob` capped (200 chars, 8 wildcards) + schema `max_length`; stale-check catch widened. **Open (deferred to P12b):** service lock held during refresh embedding (bounded by Ollama `timeout_s`); `ken_status` shows absolute root; guard scans trimmed snippet not full chunk; deleted-file chunks served until refresh; `find_symbol` MAX_SCAN crowding; hybrid fts debug log may include query text under --debug.
- Tests: `tests/unit/mcp/` — service (fakes), in-process `mcp.Client`, real stdio subprocess (`tests/mcp_stdio_server.py`) incl. **noisy embedder writing to print() and raw fd 1 during auto-refresh -> protocol intact**, Ollama-down (find_symbol ok, search degraded).

### P6a (done)
- `eval/{dataset,metrics,baselines,runner,report}.py`, hidden `ken eval <yaml> --embedders --modes --chunking --headers --out`. Runner indexes a **working copy** in the global cache (never writes into the evaluated repo), shares one embedding cache across configs, records build time / index size / p50 query, file-level + symbol-level Recall@5/10 + MRR, per question type. `search(mode=hybrid|vector|fts)`. Keyword-only configs use a stub embedder (no Ollama needed).
- Grep baseline: ripgrep if on PATH, else pure-Python count (ripgrep is NOT installed on this host).

### P6b (prepared, HUMAN-GATE)
- Dataset `eval/datasets/ken-self.yaml`: 30 dogfood questions on this repo (15 conceptual, 10 identifier, 2 cross-file, 3 docs). Drafted by the agent -> **needs user verification**.
- First offline numbers (`eval/results/ken-self-keyword-baseline.md`): ken keyword-only Recall@5 **90%**, MRR 0.69, p50 13 ms vs grep (python fallback) 60%, MRR 0.32, 172 ms. Vector/hybrid pending an embedder.
- To finish P6b: `ollama pull nomic-embed-text` (+ `qwen3-embedding:0.6b`), then `uv run ken eval eval/datasets/ken-self.yaml --embedders nomic-embed-text,qwen3-embedding:0.6b`; gate = hybrid R@5 >= grep + 10 pts AND >= vector + 3 pts; write `eval/DECISION.md`. Popular-repo datasets (Python/TS/Go) belong to P13a.

### P5 (done)
- `search/types.py`, `search/query.py` (identifier detection -> weights; `fts_terms` sanitizes operators/quotes), `search/hybrid.py` (`search`), `search/symbols.py` (`find_symbol`), CLI `ken search` (Rich + syntax-highlighted snippets, `--json`, `--explain`, `--lang/--path/--type`, `-n` lines).
- Found + fixed: small classes kept whole hid their methods from symbol boosts/find_symbol -> new `symbols` column (qualified name + own line range for every contained definition), **schema v2** (old indexes -> `ken reindex`).
- p50 latency 18 ms on this repo's index (FakeEmbedder). `rerank` param accepted, no-op until P8.

### P4b (done)
- Progressive: phase 1 = rows (vector NULL) + FTS + files.json; phase 2 = `embed_pending` (batches of 256, `Index.pending` + `Index.set_vectors` via partial-column `merge_insert`). Ollama errors in phase 2 -> `AddReport.pending/embedding_error`, keyword search still works, next `ken add` resumes. `meta.embedding_complete` tracks it; `ken status` shows %.
- `files.json` moved into each index dir (`.ken/<active_index>/files.json`) so reindex switches with one meta.json write.
- `ken reindex` (`store/reindex.py`): builds `.ken/index-<ts>-<pid>/` (`activate=False`), switches via `Index.activate()`; failure deletes the new dir and keeps the old index live. Old dirs are kept for `VERSION_RETENTION` (5 min) because Windows did NOT lock lance files and a reader crashed when the old dir vanished; long-lived readers must call `Index.reopen_if_switched()` (**P7 MCP: call it before every tool call**).
- Review (python-reviewer) -> 2 HIGH, 4 MEDIUM, all fixed: `embedding_complete=False` written before first flush; vector count/dim checked + merge errors -> KenError, refresh/meta in `finally`; rename-probe before deleting old dirs (`.dead` suffix); hardened `reopen_if_switched`; legacy `.ken/files.json` migrated; `ken reindex` outside a project -> NoIndex.
- **tree-sitter 0.26.0 bug found**: child Node objects die with a temporary parent -> native access violation (hit while chunking `src/ken/store/db.py`). Pinned `tree-sitter==0.25.2`; smoke test `test_child_nodes_outlive_temporary_parent` guards it. Also `_text()` slices source bytes by offset instead of `Node.text`.
- Review (python-reviewer) -> 2 HIGH, 4 MEDIUM, all fixed: `embedding_complete=False` written before first flush; vector count/dim checked + merge errors -> KenError, refresh/meta in `finally`; rename-probe before deleting old dirs (`.dead` suffix); hardened `reopen_if_switched`; legacy `.ken/files.json` migrated; `ken reindex` outside a project -> NoIndex.
- **tree-sitter 0.26.0 bug found**: child Node objects die with a temporary parent -> native access violation (hit while chunking `src/ken/store/db.py`). Pinned `tree-sitter==0.25.2`; smoke test `test_child_nodes_outlive_temporary_parent` guards it. Also `_text()` slices source bytes by offset instead of `Node.text`.
- Deferred (P13 perf): process-pool overlap of parse/chunk with embedding — phase 1 on 57 files takes ~0.6 s, embedding dominates and is already concurrent over HTTP.

### P4a (done)
- `store/schema.py` (Arrow schema; `vector` = nullable `fixed_size_list<float32>[dim]`), `store/meta.py` (`Meta`, `FileEntry`, atomic JSON with Windows replace retries), `store/db.py` (`Index.open/create`, `write_lock` -> `IndexLocked`, `delete_files` with `sql_string`, `add_chunks`, `refresh` = FTS index create-once + `optimize(cleanup_older_than=VERSION_RETENTION=5min)`), `store/indexer.py` (`open_or_create`, `index_folder` -> `AddReport`), `store/status.py`, CLI `add/status/list/clear`.
- LanceDB notes: `to_lance()` needs pylance (not installed) -> column scans via `table.search().select([...]).limit(None)`; `optimize(cleanup_older_than=0)` breaks concurrent readers -> 5 min retention; `LANCE_LOG=error` set before import (Rust deprecation chatter); readers use `read_consistency_interval=0`.
- Index is self-healing: rows deleted before re-add, files.json checkpoint per 256-chunk flush, orphan sweep (`indexed_paths() - files.json`).
- Smoke (fake embedder) on `src/ken`: 57 files -> 378 chunks in 0.6 s; re-run embeds nothing.
- Review (python-reviewer) -> 3 HIGH, 8 MEDIUM, all fixed: `add_folder` locks before create; `create` overwrites stale tables; checkpoint-before each flush (crash + revert converges); orphan sweep only when row count != files.json; modified set (no O(n^2)); fsync + KenError on JSON writes; corrupt files.json -> full re-index; `clear` locks + removes meta.json first; readers never create tables; `update_meta` re-reads; transiently unreadable files kept.

### P3b (done)
- `chunk/prose.py` (headings -> paragraphs/fenced blocks -> sentences, packed under cap with ~12% overlap inside a section; heading opens a new chunk once current is >=25% full; oversized fences split by lines; `symbol_type="doc"`, `symbol_name` = section heading), `chunk/identifiers.py` (`search_text`), `chunk/context_header.py` (File / Symbol / Signature / relevant Imports; 80-token reserve), `chunk/assemble.py` (`chunk_file`).
- Routing: code -> `chunk_code`; prose -> `prose_spans`; pdf -> prose + page mapping; notebook -> per cell by `# %% [code]` marker (code cells chunked as code with real line numbers).
- Smoke on this repo: 90 files -> ~650 chunks, 0 fallback files; secret warnings for test fixtures + the plan's literal key header (expected).
- RAG review (ecc:rag-pipeline-reviewer) -> 2 HIGH, 7 MEDIUM, all fixed with regression tests: module-header ranges never span other symbols; adjacent doc comments attach to the symbol below (per-language prefixes, `#include`/`#!` excluded); merges never swallow code and cap at 3 names; prose overlap can't exceed cap (separator tokens counted); oversized fences keep newlines; position-independent chunk ids + duplicates kept; split-part headers truncated to cap/4; import relevance handles `::`, dotted, Go blocks, rejects prose lines.
- INTERFACES change: `chunk_file` returns `ChunkedFile` (warnings for `ken status`), chunk_id formula.

### P3a (done)
- `chunk/types.py` (`Span` = chunker output, 1-based inclusive lines; `Definition` = extracted symbol, 0-based rows), `chunk/languages.py` (node specs for the 11 bundled grammars; `get_parser` is a per-process `lru_cache` -> spawn-safe), `chunk/treesitter.py`, `chunk/py_ast.py` (used when tree-sitter reports syntax errors), `chunk/window.py`, `chunk/code.py` (`chunk_code(text, language, cap_tokens, strategy=, first_line=)`).
- Behaviour: one/more `module` spans for top-level code outside definitions; small classes kept whole; oversized classes split into header (fields; dropped when it is only the signature) + `method` spans with `parent_symbol`; oversized functions split into windows with `signature + docstring + "    ..."` prepended to parts 2..n; adjacent tiny (<=48 tok) siblings merged with `symbol_name = "a, b, c"` (P5 `find_symbol` must split on ", "); namespaces (`mod`, C++ `namespace`, TS `namespace`) -> `module` with children kept as functions; Go methods get receiver as parent; unsupported languages -> overlapping line windows with `is_fallback=True`; `strategy="window"` -> windows without fallback flag.
- Moved to P3b (assembly): chunk-id/hash, duplicate-chunk skip, cap from `chunk_token_cap(settings, profile)`. Header token reserve also handled in P3b.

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

- 2026-11-05 (P5): schema v2 adds `symbols` column; INTERFACES Search section rewritten to the real API.
- 2026-11-05 (P4b): tree-sitter pinned to 0.25.2 (0.26.0 node-lifetime crash).

- 2026-11-05 (P4b): tree-sitter pinned to 0.25.2 (0.26.0 node-lifetime crash).

## Change log (plan mutations)
- 2026-11-05: user: "all checking can be done after the project" -> P7 tagged `phase-7-done` with its HUMAN-GATE deferred (like P6b); all manual/model checks (P6b eval, P7 Claude Code tool choice, P9/P11 real-model runs, Docker runs) move to a post-build verification pass.
- 2026-11-05 (P9): INTERFACES — `SearchResult.page_end`; `answer/context.FileView` public (used by agent tools).
- 2026-11-05 (P8): INTERFACES — `search(..., reranker=)`, `SearchResponse.reranked`, new Answer context section; P8.4 rerank decision deferred with P6b.
- 2026-11-05: P6b (HUMAN-GATE) deferred; P7/P8/P10 start on provisional defaults (nomic-embed-text) per user instruction "focus on building a complete one first". Defaults revisited when P6b runs.
- 2026-11-05 (P4a): INTERFACES Store section rewritten to the real API (`add_folder`, module `write_lock`).
- 2026-11-05 (P3b): INTERFACES — `chunk_file -> ChunkedFile`, position-independent `chunk_id`, duplicates kept.
- 2026-11-04 (P1): INTERFACES — `LLMSettings.min_num_ctx`, `OllamaRequestFailed`, `ModelNotPulled(fix=)`, `LLMBackend.num_ctx()`, `options` optional, `profile_hash(backend=)`, embedder `backend`/`close()`.
- 2026-11-04 rev 2: adversarial review applied — split P3/P4/P6/P12/P13; added INTERFACES.md, HUMAN-GATEs, numeric P6 gate, LanceDB FTS refresh/merge_insert, Windows-safe reindex swap, MCP stdout safety, dirty-tree resume step.
