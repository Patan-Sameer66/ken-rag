#!/usr/bin/env bash
# One-time setup after moving ken-rag to a new machine (see plans/PROGRESS.md "Resume on a new machine").
# Run from anywhere:   bash scripts/setup-new-machine.sh
# Works in Linux/macOS shells and Git Bash on Windows. Safe to re-run.
set -uo pipefail
cd "$(dirname "$0")/.."

ok() { printf '  [ok]   %s\n' "$1"; }
bad() { printf '  [MISSING] %s\n' "$1"; missing=1; }
missing=0

echo "== 1. tools"
command -v git >/dev/null && ok "git $(git --version | cut -d' ' -f3)" || bad "git  -> https://git-scm.com/downloads"
command -v uv >/dev/null && ok "uv $(uv --version | cut -d' ' -f2)" || bad "uv   -> https://docs.astral.sh/uv/getting-started/installation/"
command -v ollama >/dev/null && ok "ollama $(ollama --version 2>/dev/null | awk '{print $NF}')" || bad "ollama -> https://ollama.com/download"
if [ "$missing" -ne 0 ]; then echo "Install the missing tools, then run this script again."; exit 1; fi

echo "== 2. git state"
git worktree prune && ok "stale worktrees pruned"
git status --short | grep -q . && echo "  [warn] uncommitted changes present (see CLAUDE.md: recover them first)" || ok "working tree clean"
echo "  last commit: $(git log --oneline -1)"
echo "  phase tags:  $(git tag -l 'phase-*' | wc -l | tr -d ' ')"

echo "== 3. python environment"
uv sync || { echo "uv sync failed (behind a TLS-intercepting proxy/antivirus? try: UV_SYSTEM_CERTS=1 uv sync)"; exit 1; }
ok "uv sync"

echo "== 4. tests (no Ollama needed)"
uv run pytest -q -p no:cacheprovider 2>&1 | tail -3

echo "== 5. Ollama models (embedders only; chat models are tested in the VMs)"
if ! ollama list >/dev/null 2>&1; then
    echo "  Ollama is not running. Start it in another terminal with:  ollama serve"
    echo "  then run:  ollama pull nomic-embed-text && ollama pull qwen3-embedding:0.6b"
else
    ollama pull nomic-embed-text && ollama pull qwen3-embedding:0.6b && ok "embedders pulled"
fi

echo
echo "== next"
echo "  - Check CLAUDE.md 'Host notes': the old machine's Norton/TLS workarounds may not apply here."
echo "  - Open Claude Code in this folder and say: read plans/PROGRESS.md and continue"
echo "    (first task: the qwen3-embedding eval rerun, then eval/DECISION.md)."
