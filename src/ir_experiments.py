"""Final experiments for the IT550 project: six metrics (P@5, R@10, F1@10, MRR@10,
nDCG@10, MAP@100), RRF / weighted RRF / score fusion sweeps, paired bootstrap,
win/loss counts, two-fold check of the score-fusion weight, query-type groups
and BM25 k1/b sensitivity.  Used by the last cells of the notebook."""
import numpy as np, time, json, math, re, random
TOKEN = re.compile(r"[a-z0-9]+")
def tokenize(t): return TOKEN.findall(t.lower())
def metrics(ranked, rel):
    h10 = sum(d in rel for d in ranked[:10])
    p10 = h10 / 10; r10 = h10 / len(rel)
    f1 = 0.0 if h10 == 0 else 2 * p10 * r10 / (p10 + r10)
    mrr = next((1.0 / i for i, d in enumerate(ranked[:10], 1) if d in rel), 0.0)
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:10], 1) if d in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), 10) + 1))
    hits = 0; ap = 0.0
    for i, d in enumerate(ranked[:100], 1):
        if d in rel:
            hits += 1; ap += hits / i
    return {'P@5': sum(d in rel for d in ranked[:5]) / 5, 'R@10': r10, 'F1@10': f1, 'MRR@10': mrr, 'nDCG@10': dcg / ideal, 'MAP@100': ap / len(rel)}
NAMES = ['P@5', 'R@10', 'F1@10', 'MRR@10', 'nDCG@10', 'MAP@100']
def evaluate(run, qrels):
    pq = {q: metrics(run.get(q, []), rel) for q, rel in qrels.items()}
    return {m: float(np.mean([v[m] for v in pq.values()])) for m in NAMES}, pq
def rrf(rankings, k=60, weights=None, top=100):
    weights = weights or [1.0] * len(rankings); sc = {}
    for w, rk in zip(weights, rankings):
        for r, d in enumerate(rk, 1): sc[d] = sc.get(d, 0.0) + w / (k + r)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])][:top]
def mm(s):
    lo, hi = min(s.values()), max(s.values())
    return {d: 0.0 for d in s} if hi == lo else {d: (v - lo) / (hi - lo) for d, v in s.items()}
def score_fusion(bs, ds, alpha=0.5, top=100):
    b, d = mm(bs), mm(ds); f = {x: alpha * d.get(x, 0.0) + (1 - alpha) * b.get(x, 0.0) for x in set(b) | set(d)}
    return [x for x, _ in sorted(f.items(), key=lambda x: -x[1])][:top]
def boot(a, b, n=10000, seed=0):
    diff = np.asarray(b, float) - np.asarray(a, float); rng = np.random.default_rng(seed)
    m = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]
def wl(pa, pb, metric='nDCG@10', tol=1e-9):
    a = sum(pa[q][metric] - pb[q][metric] > tol for q in pa); b = sum(pb[q][metric] - pa[q][metric] > tol for q in pa)
    return {'A_wins': a, 'B_wins': b, 'ties': len(pa) - a - b}
def run_bm25(corpus, doc_ids, queries, k1, b, top=100):
    from rank_bm25 import BM25Okapi
    t0 = time.time(); bm = BM25Okapi([tokenize(corpus[d]) for d in doc_ids], k1=k1, b=b); build = time.time() - t0
    run, sc, lat = {}, {}, []
    for q, text in queries.items():
        t = time.perf_counter(); s = bm.get_scores(tokenize(text)); idx = np.argsort(-s)[:top]; lat.append((time.perf_counter() - t) * 1000)
        run[q] = [doc_ids[i] for i in idx]; sc[q] = {doc_ids[i]: float(s[i]) for i in idx}
    return run, sc, float(np.mean(lat)), build
def run_dense(doc_emb, doc_ids, queries, enc_q, top=100):
    run, sc, lat = {}, {}, []
    for q, text in queries.items():
        t = time.perf_counter(); e = enc_q(text); s = doc_emb @ e; idx = np.argpartition(-s, top)[:top]; idx = idx[np.argsort(-s[idx])]; lat.append((time.perf_counter() - t) * 1000)
        run[q] = [doc_ids[j] for j in idx]; sc[q] = {doc_ids[j]: float(s[j]) for j in idx}
    return run, sc, float(np.mean(lat))
def qtype(t):
    w = t.lower().split()[0] if t.split() else ''
    return w if w in ('who', 'when', 'what', 'where', 'how', 'which') else 'other'
def full_experiments(corpus, queries, qrels, doc_emb, enc_q, log=print):
    doc_ids = list(corpus); out = {}; res = {}; lat = {}
    run_b, sc_b, lat_b, build = run_bm25(corpus, doc_ids, queries, 1.5, 0.75)
    run_d, sc_d, lat_d = run_dense(doc_emb, doc_ids, queries, enc_q)
    res['BM25'] = evaluate(run_b, qrels); res['Dense'] = evaluate(run_d, qrels); lat['BM25'] = lat_b; lat['Dense'] = lat_d
    log('BM25 index build s', round(build, 1), '| BM25 ms/q', round(lat_b, 1), '| Dense ms/q', round(lat_d, 1))
    for k in (1, 10, 30, 60, 100): res['RRF(k=%d)' % k] = evaluate({q: rrf([run_b[q], run_d[q]], k=k) for q in qrels}, qrels)
    for w in (0.25, 0.5, 1, 2, 4): res['wRRF(w=%s)' % w] = evaluate({q: rrf([run_b[q], run_d[q]], k=60, weights=[1.0, w]) for q in qrels}, qrels)
    alphas = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    for a in alphas: res['Score(a=%s)' % a] = evaluate({q: score_fusion(sc_b[q], sc_d[q], alpha=a) for q in qrels}, qrels)
    fl = []
    for q in qrels:
        t = time.perf_counter(); rrf([run_b[q], run_d[q]], k=60); fl.append((time.perf_counter() - t) * 1000)
    lat['RRF(k=60)'] = lat_b + lat_d + float(np.mean(fl))
    out['table'] = {n: dict(m, latency_ms=lat.get(n)) for n, (m, _) in res.items()}
    nd = lambda n: [res[n][1][q]['nDCG@10'] for q in qrels]
    out['boot'] = {'BM25->Dense': boot(nd('BM25'), nd('Dense')), 'BM25->RRF60': boot(nd('BM25'), nd('RRF(k=60)')), 'Dense->RRF60': boot(nd('Dense'), nd('RRF(k=60)')), 'Dense->Score0.8': boot(nd('Dense'), nd('Score(a=0.8)')), 'Dense->Score0.7': boot(nd('Dense'), nd('Score(a=0.7)'))}
    out['win_loss'] = {'BM25_vs_Dense': wl(res['BM25'][1], res['Dense'][1]), 'Dense_vs_RRF60': wl(res['Dense'][1], res['RRF(k=60)'][1]), 'Dense_vs_Score0.8': wl(res['Dense'][1], res['Score(a=0.8)'][1])}
    # alpha chosen on one half of the queries, tested on the other half
    qids = sorted(qrels); rng = random.Random(0); rng.shuffle(qids); half = len(qids) // 2; A, Bq = qids[:half], qids[half:]; held = {}; chosen = []
    for tr, te in ((A, Bq), (Bq, A)):
        best = max(alphas, key=lambda a: np.mean([res['Score(a=%s)' % a][1][q]['nDCG@10'] for q in tr])); chosen.append(best)
        for q in te: held[q] = res['Score(a=%s)' % best][1][q]['nDCG@10']
    out['cv_alpha'] = {'chosen_alphas': chosen, 'heldout_nDCG@10': float(np.mean(list(held.values()))), 'dense_nDCG@10': float(np.mean(nd('Dense'))), 'boot_dense_to_heldout': boot(nd('Dense'), [held[q] for q in qrels])}
    grp = {}
    for q, t in queries.items(): grp.setdefault(qtype(t), []).append(q)
    out['groups'] = {g: dict(n=len(ids), **{n: round(float(np.mean([res[n][1][q]['nDCG@10'] for q in ids])), 4) for n in ('BM25', 'Dense', 'RRF(k=60)')}) for g, ids in grp.items()}
    out['avg_words'] = round(float(np.mean([len(t.split()) for t in queries.values()])), 2)
    # first queries (in query order, not hand-picked) where one method ranks the relevant passage better
    def rank_of(run, q): return next((i for i, d in enumerate(run[q], 1) if d in qrels[q]), None)
    better = lambda x, y: [q for q in qrels if res[x][1][q]['nDCG@10'] > res[y][1][q]['nDCG@10'] + 1e-9][:2]
    ex = lambda ids: [{'query': queries[q], 'bm25_rank': rank_of(run_b, q), 'dense_rank': rank_of(run_d, q)} for q in ids]
    out['examples'] = {'bm25_wins': ex(better('BM25', 'Dense')), 'dense_wins': ex(better('Dense', 'BM25'))}
    # BM25 k1 / b sensitivity
    sens = {}
    for k1, b in ((1.5, 0.75), (0.9, 0.4), (1.2, 0.75), (2.0, 0.75), (1.5, 0.5), (1.5, 0.9)):
        if (k1, b) == (1.5, 0.75): m = res['BM25'][0]
        else: m = evaluate(run_bm25(corpus, doc_ids, queries, k1, b)[0], qrels)[0]
        sens['k1=%s,b=%s' % (k1, b)] = {n: round(m[n], 4) for n in NAMES}
    out['bm25_sensitivity'] = sens
    return out
def print_report(out, log=print):
    log('TABLE name,' + ','.join(NAMES) + ',latency_ms')
    for n, r in out['table'].items(): log(n + ',' + ','.join('%.4f' % r[m] for m in NAMES) + ',' + ('' if r['latency_ms'] is None else '%.2f' % r['latency_ms']))
    for k, v in out['boot'].items(): log('BOOT', k, v)
    for k, v in out['win_loss'].items(): log('WL', k, v)
    log('CV', out['cv_alpha']); log('AVGWORDS', out['avg_words'])
    for g, v in out['groups'].items(): log('GROUP', g, v)
    for k, v in out['bm25_sensitivity'].items(): log('BM25SENS', k, v)
