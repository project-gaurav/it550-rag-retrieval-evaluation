#!/usr/bin/env python
"""Run the whole IT550 experiment on this computer (VS Code friendly).

    python run_experiments.py            # full run: 500 queries, 30,597 passages
    python run_experiments.py --smoke    # 2-minute check that everything is installed

What it does
  1. builds the fixed BEIR NQ subset (seed 42) from Hugging Face `mteb/nq`;
  2. encodes the passages with all-MiniLM-L6-v2 on the best device found
     (CUDA GPU > Apple GPU/MPS > CPU);
  3. runs BM25, dense retrieval and every fusion variant, plus the bootstrap,
     held-out check, BM25 k1/b sweep and query-type split;
  4. writes everything to results/<run id>/ (results.json, results.csv,
     run_log.txt) and updates results/LATEST.

The report is built only from results.json, so its numbers are the numbers
printed here.   Then run:  python report/build_report_data.py
"""
import argparse
import csv
import datetime
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hardware import environment, pick_device, set_seeds          # noqa: E402
from ir_experiments import NAMES, full_experiments, print_report    # noqa: E402
from rag_utils import build_subset_iter                             # noqa: E402

FULL_CORPUS_PASSAGES = 2681468   # passages in BEIR NQ (shown in the ideation deck as ~2.68M)


class Tee:
    """Print to the screen and to run_log.txt at the same time."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--distractors", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=0, help="0 = 256 on GPU, 128 on CPU")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--smoke", action="store_true", help="tiny run (30 queries, 1,000 distractors) to test the setup")
    args = ap.parse_args()
    if args.smoke:
        args.queries, args.distractors = 30, 1000

    t_start = time.time()
    device = pick_device(args.device)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}_{device}" + ("_smoke" if args.smoke else "")
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Tee(run_dir / "run_log.txt")
    set_seeds(args.seed)
    env = environment(device)
    log("run id:", run_id)
    log("environment:", json.dumps(env))

    # ---- 1. data -------------------------------------------------------
    from datasets import load_dataset
    log("building subset (streams the full corpus once, about 2.68M passages) ...")
    t0 = time.time()
    corpus, queries, qrels, total = build_subset_iter(
        load_dataset("mteb/nq", "corpus", split="corpus", streaming=True),
        load_dataset("mteb/nq", "queries", split="queries", streaming=True),
        load_dataset("mteb/nq", "default", split="test", streaming=True),
        args.queries, args.distractors, args.seed)
    subset_s = time.time() - t0
    rel_per_query = sum(len(v) for v in qrels.values()) / len(qrels)
    log(f"subset: {len(queries)} queries, {len(corpus)} passages, {rel_per_query:.2f} relevant per query "
        f"(read {total} passages in {subset_s:.0f} s)")

    # ---- 2. dense encoding on the best device ----------------------------
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=device)
    bs = args.batch_size or (128 if device == "cpu" else 256)
    doc_ids = list(corpus)
    texts = [corpus[d] for d in doc_ids]
    model.encode(texts[:64], batch_size=bs, normalize_embeddings=True, convert_to_numpy=True)   # warm-up
    log(f"encoding {len(texts)} passages on {device} (batch size {bs}) ...")
    t0 = time.perf_counter()
    doc_emb = model.encode(texts, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    encode_s = time.perf_counter() - t0
    log(f"encoded {doc_emb.shape} in {encode_s:.1f} s ({len(texts) / encode_s:.0f} passages/s)")

    def enc_q(text):
        return model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    enc_q("warm up")

    # ---- 3. all experiments ------------------------------------------------
    t0 = time.time()
    out = full_experiments(corpus, queries, qrels, doc_emb, enc_q, log=log)
    experiments_s = time.time() - t0
    out.update({
        "seed": args.seed, "n_queries": len(qrels), "n_passages": len(corpus),
        "rel_per_query": round(rel_per_query, 2), "corpus_total": total,
        "model": args.model, "smoke_test": bool(args.smoke), "run_id": run_id,
        "environment": env,
        "timings": {"subset_build_s": round(subset_s, 1), "dense_encode_s": round(encode_s, 1),
                    "dense_passages_per_s": round(len(texts) / encode_s, 1),
                    "experiments_s": round(experiments_s, 1),
                    "total_runtime_s": round(time.time() - t_start, 1),
                    "encode_batch_size": bs},
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    print_report(out, log=log)

    # ---- 4. save -----------------------------------------------------------
    (run_dir / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with open(run_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + NAMES + ["latency_ms"])
        for n, r in out["table"].items():
            w.writerow([n] + [f"{r[m]:.4f}" for m in NAMES] + ["" if r["latency_ms"] is None else f"{r['latency_ms']:.2f}"])
    if not args.smoke:
        (Path(args.out) / "LATEST").write_text(run_id + "\n")
    log(f"saved {run_dir}/results.json   (total {time.time() - t_start:.0f} s)")
    if args.smoke:
        log("smoke test finished: the setup works. Now run the full experiment: python run_experiments.py")
    else:
        log("next: python report/build_report_data.py && make -C report")


if __name__ == "__main__":
    main()
