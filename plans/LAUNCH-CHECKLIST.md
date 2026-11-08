# Launch checklist (post-build verification pass + v1.0.0 release)

Everything below was deferred while building ("all checking can be done after the project").
Work top to bottom; tick items here and record results in PROGRESS.md.

## 1. Real models (needs `ollama serve`)
- [ ] `ollama pull nomic-embed-text` and `ollama pull qwen3-embedding:0.6b`; `ollama pull qwen2.5:3b` + one 8B model.
- [ ] **P6b**: verify `eval/datasets/ken-self.yaml` expectations, then
      `uv run ken eval eval/datasets/ken-self.yaml --embedders nomic-embed-text,qwen3-embedding:0.6b`;
      gate = hybrid R@5 >= grep + 10 pts AND >= vector + 3 pts; write `eval/DECISION.md`; update `defaults.toml` if a different embedder wins.
- [ ] **P8.4 rerank**: `uv tool install 'ken-rag[onnx]'` (or `uv sync --extra onnx`), `ken model pull --onnx BAAI/bge-reranker-base`,
      eval with `--rerank on,off`; default-on only if R@5 +2 pts and p50 < 500 ms. Append to DECISION.md.
- [ ] **P9/P11 manual**: `ken ask` and `ken chat` on this repo with qwen2.5:3b and the 8B model; note quality + first-token latency.
- [ ] TS + Go eval datasets on popular repos (pinned `repo_url` + `commit`), run the eval on all 3 repos (P13a).

## 2. Agents
- [ ] **P7 HUMAN-GATE**: `claude mcp add ken -- ken mcp` in an indexed repo; 5 conceptual questions; count `ken_search` choices (target >= 4/5, else iterate `src/ken/mcp/descriptions.py`).
- [ ] **P13a**: `uv run python scripts/agent_bench.py --dry-run`, then `--yes` (40 paid runs); review `eval/AGENT-BENCH.md`.
      Note: your global `~/.claude` settings/hooks apply to headless runs — run with a clean profile if they add noise.
- [ ] Plugin: `/plugin marketplace add <repo path or URL>`, `/plugin install ken@ken`, confirm tools + skill load.

## 3. Clean machines
- [ ] Install Docker Desktop (WSL2); `scripts/run-docker-scenarios.sh` -> all PASS (P12a).
- [ ] Install VirtualBox + Vagrant; `uv build --wheel -o dist`; follow `plans/VM-CHECKLIST.md`; fill `plans/VM-RESULTS.md` (7/7, P12b).

## 4. Release (P13c)
- [ ] Python 3.14: see PROGRESS P13c note; widen `requires-python` only if the suite passed on 3.14.
- [ ] `uvx --from dist/ken_rag-*.whl ken --help` + `ken add` on a fixture in a clean container.
- [ ] Sanitizer findings resolved (PROGRESS P13c); decide whether `plans/`, specs and `CLAUDE.md` ship in the public repo.
- [ ] Record demos (`docs/demos/README.md`); README numbers only from DECISION.md / AGENT-BENCH.md.
- [ ] Publish the eval dataset as its own repo (needs GitHub; no `gh` on this host).
- [ ] Remaining security items in PROGRESS (P12b "Open") reviewed.
- [ ] Bump version to 1.0.0 in `pyproject.toml` (+ `plugins/ken/.claude-plugin/plugin.json`), tag `v1.0.0`, publish to PyPI.
- [ ] Launch posts (spec v2 §10): Show HN, r/LocalLLaMA, r/ClaudeAI, r/commandline.
