"""Eval output: a README-ready markdown table + raw JSON."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from ken.eval.runner import EvalRun


def to_markdown(run: EvalRun) -> str:
    lines = [
        f"## ken eval: {run.dataset}",
        "",
        f"{run.questions} questions · commit `{(run.commit or 'local')[:12]}` · ken {run.ken_version} · {run.hardware}",
        "",
        "| config | Recall@5 | Recall@10 | MRR | symbol R@5 | p50 query | build | index |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in sorted(run.results, key=lambda r: -r.file_scores.recall_at_5):
        f, s = result.file_scores, result.symbol_scores
        lines.append(
            f"| {result.config.label} | {_pct(f.recall_at_5)} | {_pct(f.recall_at_10)} | {f.mrr:.3f} | "
            f"{_pct(s.recall_at_5) if s else '-'} | {result.median_query_ms} ms | "
            f"{f'{result.build_seconds}s' if result.build_seconds is not None else '-'} | "
            f"{f'{result.index_mb} MB' if result.index_mb is not None else '-'} |"
        )
    note = "Recall@k: share of questions whose expected file is in the top k (file level, comparable to grep)."
    lines += ["", note, ""]
    best = max(run.results, key=lambda r: r.file_scores.recall_at_5, default=None)
    if best is not None and best.by_type:
        lines += [f"### By question type ({best.config.label})", ""]
        lines += ["| type | n | Recall@5 | MRR |", "|---|---:|---:|---:|"]
        for kind, scores in best.by_type.items():
            lines.append(f"| {kind} | {scores.n} | {_pct(scores.recall_at_5)} | {scores.mrr:.3f} |")
    return "\n".join(lines) + "\n"


def write_report(run: EvalRun, out_dir: Path, stamp: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"{run.dataset}-{stamp}.md"
    raw = out_dir / f"{run.dataset}-{stamp}.json"
    md.write_text(to_markdown(run), encoding="utf-8")
    raw.write_text(json.dumps(dataclasses.asdict(run), indent=2), encoding="utf-8")
    return md, raw


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"
