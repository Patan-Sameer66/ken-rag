"""P13a runner: Claude Code on eval/agent-bench/tasks.yaml with vs without ken. PAID (Anthropic API usage).

    uv run python scripts/agent_bench.py --dry-run          # show what would run, no API calls
    uv run python scripts/agent_bench.py --yes              # run all 20 tasks x 2 conditions
    uv run python scripts/agent_bench.py --only a01,a02 --yes

Needs: `claude` (Claude Code) and `ken` on PATH, Ollama running with the configured embedder (the
with-ken copy is indexed first). Each condition gets its own clean export of the pinned commit, with
plans/, eval/ and CLAUDE.md removed (they name the answers). Writes eval/AGENT-BENCH.md + raw JSON.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from ken.eval.agent_bench import (
    CONDITIONS,
    BenchSpec,
    Condition,
    RunResult,
    claude_command,
    load_spec,
    mcp_config,
    parse_stream,
    to_markdown,
)
from ken.paths import global_cache_dir
from ken.sysexec import find_executable

REPO = Path(__file__).resolve().parents[1]
LEAKY = ("plans", "eval", "CLAUDE.md", ".claude")
RUN_TIMEOUT_S = 900


def export(commit: str, target: Path) -> Path:
    """Clean copy of `commit` at `target` (never the live checkout)."""
    if target.exists():
        shutil.rmtree(target)
    archive = target.with_suffix(".zip")
    git = find_executable("git")
    if git is None:
        sys.exit("git is needed to export the pinned commit")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([git, "-C", str(REPO), "archive", "--format=zip", "-o", str(archive), commit], check=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    archive.unlink()
    for name in LEAKY:
        path = target / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    return target


def prepare(spec: BenchSpec, base: Path, ken: str) -> dict[Condition, Path]:
    commit = spec.commit or "HEAD"
    copies: dict[Condition, Path] = {c: export(commit, base / c) for c in CONDITIONS}
    print("indexing the with_ken copy (needs Ollama) ...", file=sys.stderr)
    subprocess.run([ken, "add", "."], cwd=copies["with_ken"], check=True)
    return copies


def main() -> int:
    args = _args()
    spec = load_spec(args.tasks)
    tasks = [t for t in spec.tasks if not args.only or t.id in args.only.split(",")]
    conditions = [c for c in CONDITIONS if c in args.conditions.split(",")]
    claude, ken = find_executable("claude"), find_executable("ken")
    if not claude or not ken:
        print("Both `claude` and `ken` must be on PATH.", file=sys.stderr)
        return 2
    base = global_cache_dir() / "agent-bench"
    configs = {c: _write_config(base / f"mcp-{c}.json", mcp_config(c, ken)) for c in conditions}
    runs = len(tasks) * len(conditions)
    if args.dry_run:
        for task in tasks[:2]:
            for c in conditions:
                print(" ".join(claude_command(claude, task, c, configs[c], args.max_turns)))
        print(f"... {runs} runs in total", file=sys.stderr)
        return 0
    if not args.yes and input(f"{runs} paid Claude Code runs. Continue? [y/N] ").strip().lower() != "y":
        return 1
    copies = prepare(spec, base, ken)
    results = [_run(claude, task, c, configs[c], copies[c], args.max_turns) for task in tasks for c in conditions]
    _write(spec, results, args.out)
    return 0


def _run(claude: str, task, condition: Condition, config: Path, cwd: Path, max_turns: int) -> RunResult:
    print(f"{task.id} {condition} ...", file=sys.stderr)
    cmd = claude_command(claude, task, condition, config, max_turns)
    try:
        done = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=RUN_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        return parse_stream([], task, condition)
    return parse_stream(done.stdout.splitlines(), task, condition)


def _write(spec: BenchSpec, results: list[RunResult], out: Path) -> None:
    out.write_text(to_markdown(spec, results), encoding="utf-8")
    raw = out.parent / "results" / f"agent-bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps([dataclasses.asdict(r) for r in results], indent=2), encoding="utf-8")
    print(f"wrote {out} and {raw}", file=sys.stderr)


def _write_config(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=REPO / "eval" / "agent-bench" / "tasks.yaml")
    parser.add_argument("--out", type=Path, default=REPO / "eval" / "AGENT-BENCH.md")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--only", default="", help="Comma-separated task ids.")
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true", help="Print the commands, make no API calls.")
    parser.add_argument("--yes", action="store_true", help="Skip the paid-usage confirmation.")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
