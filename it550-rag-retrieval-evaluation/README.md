# Evaluation of Retrieval Methods for RAG (IT550 Information Retrieval project)

BM25 vs dense retrieval vs hybrid fusion on a fixed BEIR Natural Questions subset.

**Authors:** Gaurav Meena (202303027), Jaspreet Singh (202303014)
**Guide:** Dr. Sandip Modha, Dhirubhai Ambani University

## Main results (500 queries, 30,597 passages, seed 42)

| Method | P@5 | R@10 | F1@10 | MRR@10 | nDCG@10 | MAP@100 |
|---|---|---|---|---|---|---|
| BM25 | 0.194 | 0.876 | 0.183 | 0.742 | 0.767 | 0.729 |
| Dense (all-MiniLM-L6-v2) | 0.230 | 0.980 | 0.207 | 0.907 | 0.922 | 0.900 |
| RRF (k=60) | 0.219 | 0.950 | 0.200 | 0.849 | 0.868 | 0.839 |
| Weighted RRF (dense w=4)* | 0.226 | 0.985 | 0.208 | 0.899 | 0.915 | 0.889 |
| Score fusion (alpha=0.7)* | 0.232 | 0.988 | 0.208 | 0.924 | 0.936 | 0.916 |

*Setting picked on the same queries. On held-out halves, score fusion reached nDCG@10 0.931 against 0.922 for dense (+0.009, 95% CI 0.0002 to 0.018).

Latency in the final run (CPU): dense 19.4 ms/query, BM25 112.5, RRF 131.9. Full table of all fusion settings: `results/IT550_results.csv`. Timings are from a free CPU-only Colab runtime.

## Files
- `IT550_RAG_project.ipynb` - the notebook (run in Google Colab; no GPU needed, the dense encoding of the subset takes about 25-35 min on CPU).
- `rag_utils.py` - metrics, RRF, weighted RRF, score fusion, paired bootstrap, subset builder.
- `ir_experiments.py` - final experiments: six metrics (adds F1@10 and MAP@100), fusion sweeps, held-out check of the fusion weight, BM25 k1/b sweep, query-type groups.
- `tests/` - unit tests with hand-computed examples and fake data.
- `report/IT550_RAG_report.pdf` - project report (IEEE two-column). LaTeX source in `report/source/`.
- `slides/` - presentation (LaTeX Beamer PDF, PowerPoint) and the speaking script.
- `results/IT550_results.csv` - results table.

## How to reproduce
1. Open `IT550_RAG_project.ipynb` in Google Colab and run all cells.
2. The notebook streams the BEIR NQ data from Hugging Face (`mteb/nq`) and builds the subset with seed 42 (about 18 min).
3. Then it runs BM25, dense retrieval, the fusion experiments and the paired bootstrap, and the last step (section 10) runs the final experiments.

## Limits
Subset (not the full 2.68M passages), one dataset and one dense model, CPU timings, and the best fusion weight was picked on the same subset (a held-out check is in the report). See the report for details.

## Run the tests
```
PYTHONPATH=. python tests/test_utils.py
PYTHONPATH=. python tests/test_subset.py
PYTHONPATH=. python tests/test_step2.py
PYTHONPATH=. python tests/test_experiments.py
```
