# ken-rag — agent rules

## Source of truth
- Specs: `ken-rag-spec-v2.md` + `ken-rag-spec-v3.md` (v3 overrides v2).
- Plan: `plans/ken-rag-build.md`. Contracts: `plans/INTERFACES.md`. Progress: `plans/PROGRESS.md`.

## Session start (always)
1. Read `plans/PROGRESS.md`, then the current phase in `plans/ken-rag-build.md`, then `plans/INTERFACES.md`.
2. `git status` — recover uncommitted work before anything else (commit as `wip(pN): ... (recovered)` if tests pass, else finish or restore).
3. `git log --oneline -5` and `git tag -l "phase-*"` to confirm position.

## Working rules
- Commit after every task: `wip(pN): <task>` (or conventional type), PROGRESS.md updated in the same commit.
- Phase done only when its Verify passes → `git tag phase-<id>-done`.
- Never start a phase whose dependencies are not tagged.
- HUMAN-GATE steps: prepare, write "Waiting on user" in PROGRESS.md, stop.
- Changing an INTERFACES.md contract = plan mutation → record in PROGRESS "Change log".

## Code rules
- Python 3.10–3.13, `uv`. Run: `uv run pytest -q`, `uv run ruff check .`.
- No hardcoded model names, vector dims, prompt prefixes or `num_ctx` in logic — only `src/ken/defaults.toml` and `src/ken/models/profiles.toml`.
- Unit tests never need Ollama/network: use `tests/fakes.py`. Real-Ollama tests use `@pytest.mark.ollama` (auto-skipped).
- Frozen dataclasses, small files (<400 lines), functions <50 lines.
- MCP mode: never write to stdout except protocol; use `ken.log.console()` (stderr in MCP mode).
- Writes only to project `.ken/`, global config dir, eval cache (exceptions need explicit user yes).
- Project root = nearest dir with `.ken/meta.json` (a bare `.ken/` is ignored; `~/.ken` belongs to another tool).

## Host notes (Ubuntu Linux, AWS, 8 CPU, no GPU — since 2026-11-24)
- Tools: `uv` in `~/.local/bin` (add to PATH), Ollama runs as a systemd service (`systemctl status ollama`), CPU-only.
- Node 22 (apt) installed for the ECC plugin hooks. No Docker or `gh` on this host. Pulled models: `nomic-embed-text`, `qwen3-embedding:0.6b`.
- Old Windows-host quirks (`UV_SYSTEM_CERTS=1`, Norton `SSLKEYLOGFILE` pipe) do not apply here; keep using `ken.models.ollama.safe_ssl_context()` for httpx clients anyway (portable).
