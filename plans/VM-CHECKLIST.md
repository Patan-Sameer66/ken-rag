# VM checklist (P12b HUMAN-GATE) — spec v3 F.2 scenarios 1–7

Setup: see the header of `vagrant/Vagrantfile` (build the wheel, expose host Ollama on 0.0.0.0, `vagrant up`).
Log into a VM with `vagrant ssh <name>` (Windows: `vagrant rdp windows-11` or the VirtualBox window).
Record each result in `plans/VM-RESULTS.md` (PASS / FAIL + one line of evidence).

Use a small sample repo in every VM, e.g.:
```
mkdir -p ~/demo && cd ~/demo
printf 'def merge_settings(a, b):\n    return {**a, **b}\n' > config.py
printf '# Demo\n\nSettings are merged by merge_settings.\n' > README.md
```

## 1. Clean Linux, nothing installed → `ken setup` guides, no crash  (ubuntu-4gb)
- `unset OLLAMA_HOST; ken setup` → shows the Linux install command for Ollama, finishes, no traceback.
- `ken add .` → clear "Cannot reach Ollama" error, exit 1, no traceback.
- PASS if both hold.

## 2. 4 GB RAM → small tier  (ubuntu-4gb)
- `ken model list` → LLM shown as `(hardware tier)`. Score = RAM_GB × 0.5. A "4 GB" VM usually reports ~3.8 GB
  (score ≈ 1.9) → **tiny** tier (`llama3.2:1b`); exactly 4.0 GB → small (`qwen2.5:1.5b`). Check `free -g`.
- PASS if the chosen tier matches `defaults.toml` [[tiers]] for the RAM the VM reports.

## 3. 8 GB RAM → mid tier  (ubuntu-8gb)
- `ken model list` → ~7.8 GB (score ≈ 3.9) → **medium** tier (`qwen2.5:3b`). PASS if it matches `defaults.toml`.

## 4. No git binary → filesystem mode  (ubuntu-4gb, git is not installed)
- `command -v git` prints nothing.
- With host Ollama reachable (`echo $OLLAMA_HOST` = http://10.0.2.2:11434): `ken add .` indexes the files; `ken status` shows `commit -`; add a `.gitignore` listing `README.md`, `ken add .` again → README.md is skipped/removed (ignore rules still apply without git).

## 5. Ollama stopped → MCP clear error; `ken_find_symbol` + keyword search still work  (ubuntu-8gb)
- After `ken add .` with Ollama reachable, stop host Ollama (or `export OLLAMA_HOST=http://10.0.2.2:9`).
- `ken search "merge settings"` → results + note that semantic search is unavailable (keyword only).
- MCP: run the stdio client smoke (`uv run --with mcp python -c ...` is not available in the VM; instead use Claude Code in scenario 7, or check `ken mcp` starts and waits on stdin, Ctrl+C to exit).

## 6. Clean Windows → paths, CRLF, `uv tool install`  (windows-11)
- Provisioning installed ken via `uv tool install` (check `ken --version` in a new PowerShell).
- Create files with CRLF line endings and a path > 200 chars deep; `ken add .`, `ken search`, `ken status` work; citations show `/` paths.

## 7. Claude Code in VM → MCP registration end-to-end  (ubuntu-8gb or windows-11)
- Install Claude Code in the VM, run `ken setup`, answer **yes** to "Add ken to Claude Code?".
- `claude mcp list` shows `ken`; in Claude Code ask "where are settings merged?" → it calls `ken_search` and cites `config.py`.
