"""End-to-end check with no downloads: a tiny fake corpus and a fake encoder run through
full_experiments, then the report generator turns the result into LaTeX pieces.
Run:  PYTHONPATH=src python -m pytest tests   (or: PYTHONPATH=src python tests/test_pipeline_offline.py)"""
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "report"))

from ir_experiments import NAMES, full_experiments   # noqa: E402


def tiny_world(n_docs=300, n_queries=24, seed=0):
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(400)]
    first = ["who", "what", "when", "where", "how", "which", "is"]
    corpus, queries, qrels = {}, {}, {}
    for i in range(n_docs):
        corpus[f"d{i}"] = " ".join(rng.choice(vocab) for _ in range(25))
    for j in range(n_queries):
        rel = f"d{j}"
        words = corpus[rel].split()
        queries[f"q{j}"] = rng.choice(first) + " " + " ".join(rng.sample(words, 6))
        qrels[f"q{j}"] = {rel}
    return corpus, queries, qrels


def fake_encoder(dim=64):
    def enc(text):
        v = np.zeros(dim)
        for w in text.split():
            v[hash(w) % dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v
    return enc


def run_tiny():
    corpus, queries, qrels = tiny_world()
    enc = fake_encoder()
    emb = np.stack([enc(corpus[d]) for d in corpus])
    out = full_experiments(corpus, queries, qrels, emb, enc, log=lambda *a: None)
    out.update({"seed": 0, "n_queries": len(qrels), "n_passages": len(corpus), "rel_per_query": 1.0, "corpus_total": 300,
                "model": "fake", "smoke_test": True, "run_id": "tiny_test",
                "environment": {"device": "cpu", "cpu_model": "test cpu", "gpu_name": None},
                "timings": {"dense_encode_s": 1.0, "dense_passages_per_s": 300.0, "encode_batch_size": 8, "bm25_build_s": 0.1},
                "created": "test"})
    return out


def test_full_experiments_shape():
    out = run_tiny()
    assert {"table", "boot", "win_loss", "cv_alpha", "groups", "bm25_sensitivity", "examples", "avg_words"} <= set(out)
    for name in ("BM25", "Dense", "RRF(k=60)", "wRRF(w=4)", "Score(a=0.7)"):
        assert all(0.0 <= out["table"][name][m] <= 1.0 for m in NAMES)
    assert out["table"]["BM25"]["latency_ms"] > 0


def test_report_builder_writes_every_piece():
    import build_report_data as b
    out = run_tiny()
    json.loads(json.dumps(out))   # must be JSON-serialisable
    with tempfile.TemporaryDirectory() as d:
        b.build(out, d)
        for f in ("numbers.tex", "findings.tex", "abstract.tex", "conclusion.tex", "discussion_auto.tex", "table_main.tex",
                  "table_fusion.tex", "table_boot.tex", "table_sens.tex", "table_groups.tex", "table_env.tex", "table_timing.tex",
                  "table_full.tex", "table_examples.tex", "banner.tex"):
            assert (Path(d) / f).exists(), f
        for g in ("fig_metrics.pdf", "fig_fusion.pdf", "fig_groups.pdf", "fig_pipe.pdf"):
            assert (Path(d) / "figures" / g).exists(), g
        # a number printed in the report must be the number in the results
        assert f"{out['table']['Dense']['nDCG@10']:.3f}" in (Path(d) / "table_main.tex").read_text()
        assert "smoke-test" in (Path(d) / "banner.tex").read_text()


if __name__ == "__main__":
    test_full_experiments_shape()
    test_report_builder_writes_every_piece()
    print("offline pipeline test passed")
