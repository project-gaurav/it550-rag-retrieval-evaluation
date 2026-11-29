"""Helper functions for the IT550 project:
Evaluation of Retrieval Methods for RAG (BM25 vs Dense vs Hybrid).

Everything here is plain Python + numpy so it can be unit-tested without
downloading any data.
"""
import math
import re
import numpy as np

# ---------------------------------------------------------------- text
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase word tokenizer (course: tokenization, normalisation)."""
    return _TOKEN.findall(text.lower())


# ---------------------------------------------------------------- metrics
# ranked: list of doc ids in rank order. relevant: set of relevant doc ids.
def precision_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / k


def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return sum(d in relevant for d in ranked[:k]) / len(relevant)


def reciprocal_rank(ranked, relevant, k=10):
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    """Binary-relevance nDCG, DCG = sum rel_i / log2(i+1) (lecture formula)."""
    dcg = sum(1.0 / math.log2(i + 1)
              for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate_query(ranked, relevant):
    return {
        "P@5": precision_at_k(ranked, relevant, 5),
        "R@10": recall_at_k(ranked, relevant, 10),
        "MRR": reciprocal_rank(ranked, relevant, 10),
        "NDCG@10": ndcg_at_k(ranked, relevant, 10),
    }


def evaluate_run(run, qrels):
    """run: {qid: [doc ids in rank order]}; qrels: {qid: set(doc ids)}.
    Returns (mean metrics dict, per-query metrics dict)."""
    per_q = {q: evaluate_query(run.get(q, []), rel) for q, rel in qrels.items()}
    names = ["P@5", "R@10", "MRR", "NDCG@10"]
    mean = {m: float(np.mean([v[m] for v in per_q.values()])) for m in names}
    return mean, per_q


# ---------------------------------------------------------------- fusion
def rrf(rankings, k=60, weights=None, top=100):
    """Reciprocal Rank Fusion. score(d) = sum_i w_i / (k + rank_i(d)).
    rankings: list of ranked id lists. Returns fused ranked id list."""
    weights = weights or [1.0] * len(rankings)
    score = {}
    for w, ranking in zip(weights, rankings):
        for r, d in enumerate(ranking, start=1):
            score[d] = score.get(d, 0.0) + w / (k + r)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])][:top]


def _minmax(scores):
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {d: 0.0 for d in scores}
    return {d: (s - lo) / (hi - lo) for d, s in scores.items()}


def score_fusion(bm25_scores, dense_scores, alpha=0.5, top=100):
    """Min-max scale each score list to [0,1], then
    final = alpha*dense + (1-alpha)*bm25. Docs missing from one list get 0."""
    b, d = _minmax(bm25_scores), _minmax(dense_scores)
    final = {}
    for doc in set(b) | set(d):
        final[doc] = alpha * d.get(doc, 0.0) + (1 - alpha) * b.get(doc, 0.0)
    return [x for x, _ in sorted(final.items(), key=lambda x: -x[1])][:top]


# ---------------------------------------------------------------- statistics
def paired_bootstrap(a, b, n=10000, seed=0):
    """a, b: per-query scores of two methods (same query order).
    Returns (mean diff b-a, 95% CI low, high). If CI excludes 0 the
    difference is unlikely to be luck."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diff = b - a
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- data subset
import csv, io, json, random, zipfile


def build_subset(zip_path, n_queries=500, n_distractors=30000, seed=42,
                 prefix="nq"):
    """Build a fixed, reproducible subset of a BEIR dataset zip.
    - samples n_queries test queries that have >=1 relevant passage
    - keeps ALL their relevant passages
    - adds n_distractors random other passages (reservoir sampling, one pass)
    Returns corpus {id: 'title. text'}, queries {qid: text}, qrels {qid: set}.
    """
    rng = random.Random(seed)
    with zipfile.ZipFile(zip_path) as zf:
        def _find(suffix):
            hit = [n for n in zf.namelist() if n.endswith(suffix)]
            if not hit:
                raise FileNotFoundError(f"{suffix} not found in {zip_path}")
            return hit[0]
        names = {k: _find(k) for k in
                 ("qrels/test.tsv", "queries.jsonl", "corpus.jsonl")}
        # qrels (test split)
        with zf.open(names["qrels/test.tsv"]) as f:
            rows = list(csv.reader(io.TextIOWrapper(f, "utf-8"), delimiter="\t"))
        qrels_all = {}
        for r in rows[1:]:
            if int(r[2]) > 0:
                qrels_all.setdefault(r[0], set()).add(r[1])
        # queries
        with zf.open(names["queries.jsonl"]) as f:
            qtext = {}
            for line in io.TextIOWrapper(f, "utf-8"):
                d = json.loads(line)
                qtext[d["_id"]] = d["text"]
        cand = sorted(q for q in qrels_all if q in qtext)
        chosen = rng.sample(cand, min(n_queries, len(cand)))
        qrels = {q: qrels_all[q] for q in chosen}
        queries = {q: qtext[q] for q in chosen}
        must = set().union(*qrels.values())
        # one pass over the corpus
        corpus, reservoir, seen = {}, [], 0
        with zf.open(names["corpus.jsonl"]) as f:
            for line in io.TextIOWrapper(f, "utf-8"):
                d = json.loads(line)
                text = (d.get("title", "") + ". " + d["text"]).strip(". ")
                if d["_id"] in must:
                    corpus[d["_id"]] = text
                    continue
                seen += 1
                if len(reservoir) < n_distractors:
                    reservoir.append((d["_id"], text))
                else:
                    j = rng.randint(0, seen - 1)
                    if j < n_distractors:
                        reservoir[j] = (d["_id"], text)
        for i, t in reservoir:
            corpus[i] = t
    # drop queries whose relevant passages are missing from the corpus file
    for q in list(qrels):
        qrels[q] = {d for d in qrels[q] if d in corpus}
        if not qrels[q]:
            del qrels[q]; del queries[q]
    return corpus, queries, qrels


def _passage(d):
    return ((d.get("title") or "") + ". " + d["text"]).strip(". ")


def build_subset_iter(corpus_iter, queries_iter, qrels_iter, n_queries=500,
                      n_distractors=30000, seed=42, progress=500000):
    """Same as build_subset, but reads from iterators of dict rows
    (for example Hugging Face streaming datasets), so nothing big is
    downloaded to disk.
    corpus rows:  {_id, title, text}   queries rows: {_id, text}
    qrels rows:   {query-id, corpus-id, score}
    """
    rng = random.Random(seed)
    qrels_all = {}
    for r in qrels_iter:
        if float(r["score"]) > 0:
            qrels_all.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    qtext = {str(r["_id"]): r["text"] for r in queries_iter}
    cand = sorted(q for q in qrels_all if q in qtext)
    chosen = rng.sample(cand, min(n_queries, len(cand)))
    qrels = {q: qrels_all[q] for q in chosen}
    queries = {q: qtext[q] for q in chosen}
    must = set().union(*qrels.values())
    corpus, reservoir, seen, total = {}, [], 0, 0
    for d in corpus_iter:
        total += 1
        if progress and total % progress == 0:
            print(f"  read {total} passages...", flush=True)
        did = str(d["_id"])
        if did in must:
            corpus[did] = _passage(d)
            continue
        seen += 1
        if len(reservoir) < n_distractors:
            reservoir.append((did, _passage(d)))
        else:
            j = rng.randint(0, seen - 1)
            if j < n_distractors:
                reservoir[j] = (did, _passage(d))
    for i, t in reservoir:
        corpus[i] = t
    for q in list(qrels):
        qrels[q] = {d for d in qrels[q] if d in corpus}
        if not qrels[q]:
            del qrels[q]; del queries[q]
    return corpus, queries, qrels, total


# ---------------------------------------------------------------- step 2
def dense_rank(doc_emb, q_emb, doc_ids, qids, top=100):
    """doc_emb: (N,d) and q_emb: (Q,d) numpy arrays, both L2-normalised, so the
    dot product IS cosine similarity (lecture: Semantic Search, cosine).
    Returns run {qid: [doc ids]} and scores {qid: {doc id: score}}."""
    sims = q_emb @ doc_emb.T
    run, scores = {}, {}
    for i, q in enumerate(qids):
        s = sims[i]
        idx = np.argpartition(-s, top)[:top]
        idx = idx[np.argsort(-s[idx])]
        run[q] = [doc_ids[j] for j in idx]
        scores[q] = {doc_ids[j]: float(s[j]) for j in idx}
    return run, scores


def fusion_experiments(qrels, bm25_run, bm25_scores, dense_run, dense_scores,
                       rrf_ks=(1, 10, 30, 60, 100),
                       weights=(0.25, 0.5, 1, 2, 4),
                       alphas=(0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)):
    """Runs every fusion variant. Returns {name: (mean metrics, per-query)}.
    Names: BM25, Dense, RRF(k=..), wRRF(w=..), Score(a=..)."""
    out = {}
    out["BM25"] = evaluate_run(bm25_run, qrels)
    out["Dense"] = evaluate_run(dense_run, qrels)
    for k in rrf_ks:
        run = {q: rrf([bm25_run[q], dense_run[q]], k=k) for q in qrels}
        out[f"RRF(k={k})"] = evaluate_run(run, qrels)
    for w in weights:   # weight on the dense list, BM25 weight fixed at 1
        run = {q: rrf([bm25_run[q], dense_run[q]], k=60, weights=[1.0, w])
               for q in qrels}
        out[f"wRRF(w={w})"] = evaluate_run(run, qrels)
    for a in alphas:
        run = {q: score_fusion(bm25_scores[q], dense_scores[q], alpha=a)
               for q in qrels}
        out[f"Score(a={a})"] = evaluate_run(run, qrels)
    return out


def query_groups(queries):
    """Simple, explainable query groups (no extra concepts):
    has_digit / no_digit, short (<=5 words) / long (>5 words)."""
    g = {"has_digit": [], "no_digit": [], "short(<=5w)": [], "long(>5w)": []}
    for q, t in queries.items():
        g["has_digit" if any(c.isdigit() for c in t) else "no_digit"].append(q)
        g["short(<=5w)" if len(t.split()) <= 5 else "long(>5w)"].append(q)
    return g


def win_loss(per_a, per_b, metric="NDCG@10", tol=1e-9):
    """Counts queries where method A beats B, B beats A, or they tie."""
    a_win = b_win = tie = 0
    for q in per_a:
        d = per_a[q][metric] - per_b[q][metric]
        if d > tol: a_win += 1
        elif d < -tol: b_win += 1
        else: tie += 1
    return {"A_wins": a_win, "B_wins": b_win, "ties": tie}
