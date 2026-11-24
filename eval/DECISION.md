# P6b decision — retrieval defaults

Date: 2026-11-24. Host: Ubuntu (AWS), 8 CPU, 15 GB RAM, **no GPU** (Ollama CPU-only).
Dataset: `eval/datasets/ken-self.yaml` (30 questions about this repo: 15 conceptual, 10 identifier, 3 docs, 2 cross-file).
All numbers below were measured on this host in one session; the nomic run reproduces the 2026-11-17 run on the
old Windows host exactly (93 / 90 / 87 / 57), so they are stable across machines.

## Decision

| setting | value | unchanged? |
|---|---|---|
| default embedder | `nomic-embed-text` | yes (user decision 2026-11-24) |
| alternative ("quality") embedder | `qwen3-embedding:0.6b` | documented, not default |
| chunking | `treesitter` | yes |
| contextual chunk headers | on | yes |
| k | 5 | yes |
| cross-encoder rerank | **off** | yes |

`src/ken/defaults.toml` already holds these values; no config change needed.

## Embedders (`ken-self-20261124-113908.md`, `ken-self-20261124-113336.md`)

| config | R@5 | R@10 | MRR | symbol R@5 | p50 query | index build |
|---|---:|---:|---:|---:|---:|---:|
| hybrid · qwen3-embedding:0.6b | 97% | 97% | 0.750 | 77% | 77 ms | 482 s |
| vector · qwen3-embedding:0.6b | 97% | 97% | 0.740 | 73% | 70 ms | – |
| **hybrid · nomic-embed-text** | **93%** | **97%** | **0.670** | 63% | **47 ms** | **296 s** |
| vector · nomic-embed-text | 90% | 93% | 0.651 | 63% | 41 ms | – |
| keyword only (no embedder) | 87% | 93% | 0.621 | 63% | 9 ms | 1 s |
| grep-style baseline* | 57% | 60% | 0.275 | – | 26 ms | – |

\* pure-Python fallback of the ripgrep baseline (no `rg` on the PATH).

**Gate** (hybrid R@5 ≥ grep + 10 pts AND ≥ vector + 3 pts):
- nomic-embed-text: 93 vs 57 (+36) PASS; 93 vs 90 (+3) PASS (at the boundary).
- qwen3-embedding:0.6b: 97 vs 57 (+40) PASS; 97 vs 97 (+0) FAIL as written — hybrid adds nothing at R@5 on top of
  qwen3's vectors (it still helps MRR and symbol recall).

**Why nomic stays the default:** passes the gate; 1.6x faster index build and 1.6x faster queries on CPU; 274 MB vs
639 MB model. qwen3's +4 pts R@5 is one question of 30 (within noise); its MRR gain (+0.08) is real, so it is the
documented upgrade for users with a GPU or patience (`ken model embedder qwen3-embedding:0.6b` + `ken reindex`).

## Chunking and headers (`ken-self-20261124-123409.md`, nomic, hybrid)

| chunking | headers | R@5 | R@10 | MRR | symbol R@5 |
|---|---|---:|---:|---:|---:|
| **treesitter** | **on** | **93%** | **97%** | 0.670 | 63% |
| treesitter | off | 83% | 93% | 0.684 | 73% |
| window | on | 77% | 87% | 0.540 | 23% |
| window | off | 73% | 87% | 0.536 | 23% |

Tree-sitter chunks beat fixed windows by 16 pts; headers add 10 pts R@5. Chunk size (`max_tokens = 800`) was not
ablated.

## Rerank — P8.4 (`ken-self-20261124-114711.md`, `BAAI/bge-reranker-base`, ONNX on CPU)

| config | R@5 | MRR | p50 query |
|---|---:|---:|---:|
| hybrid · nomic | 93% | 0.670 | 48 ms |
| hybrid · nomic · rerank | 87% | 0.549 | 6626 ms |
| hybrid · qwen3 | 97% | 0.750 | 74 ms |
| hybrid · qwen3 · rerank | 87% | 0.585 | 6639 ms |

Rule: default-on only if R@5 +2 pts and p50 < 500 ms. Rerank **loses** 6–10 pts and is ~100x slower on CPU → stays
off (opt-in via `[search] rerank = true`).

## Caveats
- One dataset, one (Python) repo, 30 questions: a single question is 3.3 pts. TS + Go datasets are still pending
  (LAUNCH-CHECKLIST §1).
- The question expectations in `ken-self.yaml` are agent-drafted; the P6b HUMAN-GATE asks the user to verify them.
