# Results summary (run `20261203-191245_mps`)

500 queries, 30597 passages, seed 42, dense device: mps (Apple GPU via Metal (MPS), shares memory with the CPU). Written by `report/build_report_data.py` from `results.json`.

| Method | P@5 | R@10 | F1@10 | MRR@10 | nDCG@10 | MAP@100 | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 | 0.194 | 0.876 | 0.183 | 0.742 | 0.767 | 0.729 | 37.3 |
| Dense | 0.230 | 0.980 | 0.207 | 0.907 | 0.922 | 0.900 | 8.5 |
| RRF(k=60) | 0.219 | 0.950 | 0.200 | 0.849 | 0.868 | 0.839 | 45.7 |

All settings and tests are in `results.json` and in the report.
