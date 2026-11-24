# Launch checklist (post-build verification pass + v1.0.0 release)

Everything below was deferred while building ("all checking can be done after the project").
Work top to bottom; tick items here and record results in PROGRESS.md.

## 1. Real models (needs `ollama serve`)
- [x] `nomic-embed-text`, `qwen3-embedding:0.6b`, `qwen2.5:3b` present (2026-11-17). Chat models are not compared on this host: user decision, chat models are tested in the VMs.
- [x] **P6b** (2026-11-24, new Linux host, CPU-only): nomic hybrid R@5 93% / vector 90% / keyword 87% / grep 57% (reproduces the old host); qwen3-embedding:0.6b hybrid 97% = vector 97% (fails "+3 over vector" as written). Chunking/headers ablation: treesitter+headers best. **User decision: keep nomic-embed-text.** -> `eval/DECISION.md`, README numbers updated. Remaining HUMAN-GATE: user verifies `eval/datasets/ken-self.yaml` expectations, then tag `phase-6b-done`.
- [x] **P8.4 rerank** (2026-11-24): bge-reranker-base on CPU lowers R@5 to 87% (both embedders) at p50 ~6.6 s -> stays off. In DECISION.md.
- [ ] **P9/P11 manual**: `ken ask` / `ken chat` with real chat models -> in the VMs (user decision 2026-11-17).
- [ ] TS + Go eval datasets on popular repos (pinned `repo_url` + `commit`), run the eval on all 3 repos (P13a).

## 2. Agents
- [ ] **P7 HUMAN-GATE**: `claude mcp add ken -- ken mcp` in an indexed repo; 5 conceptual questions; count `ken_search` choices (target >= 4/5, else iterate `src/ken/mcp/descriptions.py`). 2026-11-24 headless run on psf/requests: **0/5** (Grep preferred; descriptions + CLAUDE.md hint did not change it; explicit "use ken" works) — retry on a large repo; see PROGRESS "P7 result".
- [ ] **P13a**: `uv run python scripts/agent_bench.py --dry-run`, then `--yes` (40 paid runs); review `eval/AGENT-BENCH.md`.
      Note: your global `~/.claude` settings/hooks apply to headless runs — run with a clean profile if they add noise.
- [ ] Plugin: `/plugin marketplace add <repo path or URL>`, `/plugin install ken@ken`, confirm tools + skill load.

## 3. Clean machines
- [ ] Install Docker Desktop (WSL2); `scripts/run-docker-scenarios.sh` -> all PASS (P12a).
- [ ] Install VirtualBox + Vagrant; `uv build --wheel -o dist`; follow `plans/VM-CHECKLIST.md`; fill `plans/VM-RESULTS.md` (7/7, P12b).

## 4. Release (P13c)
- [ ] Python 3.14: see PROGRESS P13c note; widen `requires-python` only if the suite passed on 3.14.
- [ ] `uvx --from dist/ken_rag-*.whl ken --help` + `ken add` on a fixture in a clean container.
- [ ] Sanitizer (2026-11-08): **PASS WITH WARNINGS** — no real secrets (test fixtures are fake), no dangerous files. Decide:
  - [x] git author email / old paths in history: **keep full history unchanged** (user decision 2026-11-24: commits are shown as work history). User pushes from their own machine.
  - [ ] local username / paths: `plans/PROGRESS.md` (home dir is a git repo note), `plans/ken-rag-build.md` (absolute project path) -> redact (history keeps them unless rewritten).
  - [ ] host notes (antivirus brand, TLS interception, `UV_SYSTEM_CERTS`) in `CLAUDE.md` + `plans/PROGRESS.md` -> drop or generalize (the `ollama.py` docstring stays).
  - [ ] ship or exclude `plans/`, `ken-rag-spec-v2.md`, `ken-rag-spec-v3.md`, `CLAUDE.md` (internal build logs/specs).
  - [x] delete stray branches (`claude/p2-ingest-*`, `worktree-agent-*`): both fully merged, deleted 2026-11-24.
  - [x] local paths redacted in `plans/` (current files; history keeps them unless rewritten); sdist no longer ships `plans/`, specs, CLAUDE.md, eval results.
- [ ] Record demos (`docs/demos/README.md`); README numbers only from DECISION.md / AGENT-BENCH.md.
- [ ] Publish the eval dataset as its own repo (needs GitHub; no `gh` on this host).
- [ ] Remaining security items in PROGRESS (P12b "Open") reviewed.
- [ ] Bump version to 1.0.0 in `pyproject.toml` (+ `plugins/ken/.claude-plugin/plugin.json`), tag `v1.0.0`, publish to PyPI.
- [ ] Launch posts (spec v2 §10): Show HN, r/LocalLLaMA, r/ClaudeAI, r/commandline.
