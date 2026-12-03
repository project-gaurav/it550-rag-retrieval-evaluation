# Evaluation of Retrieval Methods for RAG

**IT550 Information Retrieval, semester project** | Dhirubhai Ambani University
**Team:** Gaurav Meena (202303027), Jaspreet Singh (202303014) | **Guide:** Dr. Sandip Modha

A RAG system is only as good as the passages it finds. In this project we compare three retrievers on a fixed
subset of the BEIR Natural Questions (NQ) benchmark:

| Method | Idea |
|---|---|
| BM25 (`rank-bm25`) | matches exact words |
| Dense (`all-MiniLM-L6-v2`) | matches meaning with embeddings |
| Hybrid | merges the two rankings: RRF, weighted RRF, score fusion |

**Our research question (from our ideation presentation):** does hybrid retrieval (BM25 + dense, fused with RRF)
work better than either method alone?

We measure P@5, R@10, F1@10, MRR@10, nDCG@10, MAP@100 and latency. We also run a paired bootstrap test, a
held-out check of the fusion weight, a BM25 `k1`/`b` sweep, and a split by query type.

## Our results

Our headline table is in [`results/SUMMARY.md`](results/SUMMARY.md). Our full report is
[`report/IT550_RAG_report.pdf`](report/IT550_RAG_report.pdf). We write both from
`results/<run>/results.json`, so they always match the run. The report names the run behind the current
files (title page and Section 6).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m pytest tests -q     # no downloads needed
python run_experiments.py --smoke            # 2-minute check (tiny subset)
python run_experiments.py                    # full run, uses CUDA / Apple GPU (MPS) if present
make report                                  # tables, figures and PDF from the newest run (needs pdflatex)
```

The full run streams the 2.68M-passage BEIR NQ corpus once from Hugging Face (`mteb/nq`) to build our subset
(seed 42: 500 test queries, their relevant passages and 30,000 random distractors).
Only dense encoding can use a GPU. BM25 and fusion run on the CPU.

## Layout

```
run_experiments.py     one command: data -> encode -> all experiments -> results/<run>/
src/                   rag_utils.py (subset, metrics, fusion), ir_experiments.py, hardware.py
tests/                 unit tests + an offline end-to-end test
results/               one folder per run (results.json, results.csv, run_log.txt); LATEST; SUMMARY.md
report/                report.tex, build_report_data.py (writes every number), generated/, IT550_RAG_report.pdf
```

## Our limits

We use a subset of the corpus (not all 2.68M passages), one dataset and one dense model. The dense model may
have seen NQ-like data during its training. We discuss this in Section 8 of our report.
