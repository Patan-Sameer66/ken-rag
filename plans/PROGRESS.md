# ken-rag — Progress

> Resume: "Read plans/PROGRESS.md, plans/ken-rag-build.md and plans/INTERFACES.md, then continue the current phase."
> Run `git status` first; recover any uncommitted work before new tasks. Update this file in the same commit as every task.

## Current
- **Phase:** P0 — Scaffold (not started)
- **Last finished task:** —
- **Next task:** P0.1 `git init` + `.gitignore` + LICENSE + commit specs/plans
- **Blockers / notes:** Ollama installed but not running (`ollama serve`). Host Python 3.14 → `uv python pin 3.12`. No `gh` CLI (local git only).

## Waiting on user (HUMAN-GATE)
- —

## Phases
| Phase | Name | Depends | Status | Tag |
|---|---|---|---|---|
| P0 | Scaffold & test harness | — | todo | |
| P1 | Model layer + hardware | P0 | todo | |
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

## Decisions log
- 2026-11-04: Spec v3 written (fixes, swappable models, quality + speed upgrades, testing/VMs).
- 2026-11-04: Local-git direct mode; checkpoint = commit per task + `phase-X-done` tag.
- 2026-11-04: PDF via pypdf (license); fastembed downloads explicit-only.
- 2026-11-04 (P0): per-language tree-sitter wheels instead of language-pack (it downloads grammars at runtime).
- 2026-11-04 (P0) LanceDB 0.41 probe: native FTS (`use_tantivy=False`) also matches rows added after index build (flat search on unindexed part) → refresh is perf-only, not correctness; nullable `vector` + `where("vector IS NOT NULL", prefilter=True)` works; `merge_insert("chunk_id")` works; each write adds a version → cleanup needed.
- 2026-11-04 (P0): `uv` needs `UV_SYSTEM_CERTS=1` on this host (TLS interception).

## Change log (plan mutations)
- 2026-11-04 rev 2: adversarial review applied — split P3/P4/P6/P12/P13; added INTERFACES.md, HUMAN-GATEs, numeric P6 gate, LanceDB FTS refresh/merge_insert, Windows-safe reindex swap, MCP stdout safety, dirty-tree resume step.
