## ken eval: ken-self

30 questions · commit `local` · ken 0.1.0 · 15.6 GB RAM, GPU 0 GB

| config | Recall@5 | Recall@10 | MRR | symbol R@5 | p50 query | build | index |
|---|---:|---:|---:|---:|---:|---:|---:|
| fts | nomic-embed-text | treesitter | 90% | 90% | 0.692 | 67% | 13.1 ms | 1.68s | 5.62 MB |
| ripgrep baseline | 60% | 77% | 0.318 | - | 172.1 ms | - | - |

Recall@k: share of questions whose expected file is in the top k (file level, comparable to grep).

### By question type (fts | nomic-embed-text | treesitter)

| type | n | Recall@5 | MRR |
|---|---:|---:|---:|
| conceptual | 15 | 87% | 0.533 |
| cross_file | 2 | 100% | 0.625 |
| docs | 3 | 100% | 0.833 |
| identifier | 10 | 90% | 0.900 |
