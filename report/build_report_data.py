#!/usr/bin/env python
"""Turn a run's results.json into the LaTeX pieces and figures of the report.

    python report/build_report_data.py                      # uses results/LATEST
    python report/build_report_data.py --run results/<run>  # a specific run

Every number in the report's Results, Setup and Discussion sections is written
by this script from results.json. Nothing is typed by hand, so the report
always matches the run it was built from. The sentences are chosen by simple
rules from the data (for example "better", "no clear difference" or "worse"
depending on the 95% bootstrap interval).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M6 = ["P@5", "R@10", "F1@10", "MRR@10", "nDCG@10", "MAP@100"]
plt.rcParams.update({"font.size": 9, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


# ------------------------------------------------------------------ helpers
def tex(s):
    """Escape text for LaTeX."""
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def sgn(x, d=3):
    return ("+" if x >= 0 else "-") + f"{abs(x):.{d}f}"


def ci_text(lo, hi, d=3):
    if (lo != 0 and round(lo, d) == 0) or (hi != 0 and round(hi, d) == 0):
        d = 4
    a = f"{lo:.{d}f}" if lo >= 0 else f"-{abs(lo):.{d}f}"
    b = f"{hi:.{d}f}" if hi >= 0 else f"-{abs(hi):.{d}f}"
    return f"{a} to {b}"


def verdict(lo, hi):
    """Read a 95% bootstrap interval of (B - A)."""
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "unclear"


def num(n):
    return f"{int(n):,}".replace(",", "{,}")


def secs(s):
    if s is None:
        return "not recorded"
    if s < 90:
        return f"{s:.1f} s"
    return f"{s / 60:.1f} min"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ tables
def table_main(R):
    T = R["table"]
    best_a = max((n for n in T if n.startswith("Score")), key=lambda n: T[n]["nDCG@10"])
    best_w = max((n for n in T if n.startswith("wRRF")), key=lambda n: T[n]["nDCG@10"])
    rows = [("BM25", "BM25"), ("Dense", "Dense (MiniLM)"), ("RRF(k=60)", "Hybrid RRF ($k{=}60$)")]
    extra = [(best_w, "Weighted RRF, best setting$^\\dagger$ (" + tex(best_w) + ")"),
             (best_a, "Score fusion, best setting$^\\dagger$ (" + tex(best_a) + ")")]
    main_best = {m: max(T[n][m] for n, _ in rows) for m in M6}

    def line(n, label):
        cells = []
        for m in M6:
            v = T[n][m]
            cells.append(f"\\textbf{{{v:.3f}}}" if n in dict(rows) and abs(v - main_best[m]) < 1e-12 else f"{v:.3f}")
        lat = T[n].get("latency_ms")
        return f"{label} & " + " & ".join(cells) + f" & {'--' if lat is None else f'{lat:.1f}'}\\\\"
    out = ["\\begin{tabular}{lccccccr}\\toprule",
           "Method & P@5 & R@10 & F1@10 & MRR@10 & nDCG@10 & MAP@100 & ms/query\\\\\\midrule"]
    out += [line(n, l) for n, l in rows]
    out.append("\\midrule")
    out += [line(n, l) for n, l in extra]
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_fusion(R):
    T = R["table"]
    ks = [n for n in T if n.startswith("RRF(k=")]
    ws = [n for n in T if n.startswith("wRRF")]
    al = [n for n in T if n.startswith("Score")]
    out = ["\\begin{tabular}{lccc}\\toprule", "Setting & nDCG@10 & MAP@100 & R@10\\\\\\midrule"]
    for title, names in (("RRF, equal weights, $k$ varies", ks), ("Weighted RRF, $k{=}60$, dense weight $w$", ws), ("Score fusion, dense share $\\alpha$", al)):
        out.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for n in names:
            lab = n.replace("RRF(k=", "$k{=}").replace("wRRF(w=", "$w{=}").replace("Score(a=", "$\\alpha{=}").replace(")", "$")
            out.append(f"\\quad {lab} & {T[n]['nDCG@10']:.3f} & {T[n]['MAP@100']:.3f} & {T[n]['R@10']:.3f}\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_boot(R):
    B, W = R["boot"], R["win_loss"]
    wl = {"BM25->Dense": "BM25_vs_Dense", "Dense->RRF60": "Dense_vs_RRF60", "Dense->Score0.8": "Dense_vs_Score0.8"}
    lab = {"BM25->Dense": "BM25 $\\to$ Dense", "BM25->RRF60": "BM25 $\\to$ RRF ($k{=}60$)", "Dense->RRF60": "Dense $\\to$ RRF ($k{=}60$)",
           "Dense->Score0.8": "Dense $\\to$ Score ($\\alpha{=}0.8$)$^\\dagger$", "Dense->Score0.7": "Dense $\\to$ Score ($\\alpha{=}0.7$)$^\\dagger$"}
    out = ["\\begin{tabular}{lccc}\\toprule", "A $\\to$ B & mean difference & 95\\% interval & B wins / A wins / ties\\\\\\midrule"]
    for k, (m, lo, hi) in B.items():
        w = W.get(wl.get(k, ""), None)
        wtxt = f"{w['B_wins']} / {w['A_wins']} / {w['ties']}" if w else "--"
        out.append(f"{lab.get(k, tex(k))} & {sgn(m)} & [{lo:.3f}, {hi:.3f}] & {wtxt}\\\\")
    cv = R["cv_alpha"]
    m, lo, hi = cv["boot_dense_to_heldout"]
    out.append(f"Dense $\\to$ held-out score fusion & {sgn(m)} & [{lo:.3f}, {hi:.3f}] & --\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_sens(R):
    S = R["bm25_sensitivity"]
    out = ["\\begin{tabular}{ccccc}\\toprule", "$k_1$ & $b$ & nDCG@10 & MAP@100 & R@10\\\\\\midrule"]
    for key, v in S.items():
        k1, b = [p.split("=")[1] for p in key.split(",")]
        out.append(f"{k1} & {b} & {v['nDCG@10']:.3f} & {v['MAP@100']:.3f} & {v['R@10']:.3f}\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_groups(R):
    G = R["groups"]
    order = sorted(G, key=lambda g: -G[g]["n"])
    out = ["\\begin{tabular}{lcccc}\\toprule", "First word & queries & BM25 & Dense & RRF ($k{=}60$)\\\\\\midrule"]
    for g in order:
        v = G[g]
        out.append(f"{tex(g)} & {v['n']} & {v['BM25']:.3f} & {v['Dense']:.3f} & {v['RRF(k=60)']:.3f}\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_examples(R):
    E = R.get("examples", {})
    rows = E.get("bm25_wins", []) + E.get("dense_wins", [])
    out = ["\\begin{tabular}{lcc}\\toprule", "Query & BM25 rank & Dense rank\\\\\\midrule"]
    for r in rows:
        out.append(f"{tex(r['query'])} & {r['bm25_rank'] if r['bm25_rank'] else 'not found'} & {r['dense_rank'] if r['dense_rank'] else 'not found'}\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_env(R):
    e, t = R["environment"], R["timings"]
    gpu = e.get("gpu_name") or "none"
    if e.get("gpu_memory_gb"):
        gpu += f" ({e['gpu_memory_gb']} GB)"
    rows = [("Run date", R.get("created")), ("Device used for dense encoding", e.get("device")), ("GPU", gpu), ("CPU", e.get("cpu_model")),
            ("Logical CPU cores", e.get("cpu_logical_cores")), ("RAM (GB)", e.get("ram_gb")), ("Operating system", e.get("os")),
            ("Python", e.get("python")), ("PyTorch", e.get("torch")), ("sentence-transformers", e.get("sentence_transformers")),
            ("rank-bm25", e.get("rank_bm25")), ("NumPy", e.get("numpy")), ("Dense encoding batch size", t.get("encode_batch_size"))]
    out = ["\\begin{tabular}{ll}\\toprule", "Item & Value\\\\\\midrule"]
    for k, v in rows:
        out.append(f"{k} & {tex('not recorded' if v in (None, '') else v)}\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_timing(R):
    t, T = R["timings"], R["table"]
    bm = t.get("bm25_build_s")
    pps = t.get("dense_passages_per_s")
    rows = [("Build the subset (stream the 2.68M-passage corpus once)", secs(t.get("subset_build_s"))),
            ("Encode all passages with MiniLM", secs(t.get("dense_encode_s"))),
            ("Encoding speed", "not recorded" if pps is None else f"{pps:.0f} passages/s"),
            ("All experiments (BM25 runs, fusion, tests)", secs(t.get("experiments_s"))),
            ("Whole run", secs(t.get("total_runtime_s"))),
            ("BM25 search, mean per query (CPU)", f"{T['BM25']['latency_ms']:.1f} ms"),
            ("Dense search incl. query encoding, mean per query", f"{T['Dense']['latency_ms']:.1f} ms"),
            ("Hybrid RRF ($k{=}60$), BM25 + dense + merge", f"{T['RRF(k=60)']['latency_ms']:.1f} ms")]
    out = ["\\begin{tabular}{lr}\\toprule", "Step & Time\\\\\\midrule"]
    for a, b in rows:
        out.append(f"{a} & {b}\\\\")
    out.append("\\bottomrule\\end{tabular}")
    return "\n".join(out)


def table_full(R):
    T = R["table"]
    out = ["\\begin{longtable}{lccccccr}\\toprule", "Method & P@5 & R@10 & F1@10 & MRR@10 & nDCG@10 & MAP@100 & ms/query\\\\\\midrule\\endhead"]
    for n, r in T.items():
        lat = r.get("latency_ms")
        out.append(f"{tex(n)} & " + " & ".join(f"{r[m]:.4f}" for m in M6) + f" & {'--' if lat is None else f'{lat:.1f}'}\\\\")
    out.append("\\bottomrule\\end{longtable}")
    return "\n".join(out)


# ------------------------------------------------------------------ findings (text chosen by rules)
def findings(R):
    T, B, W, cv = R["table"], R["boot"], R["win_loss"], R["cv_alpha"]
    n_met = sum(T["Dense"][m] > T["BM25"][m] for m in M6)
    m1, lo1, hi1 = B["BM25->Dense"]
    v1 = verdict(lo1, hi1)
    w1 = W["BM25_vs_Dense"]
    f = []
    # Finding 1
    if v1 == "better":
        s = (f"\\textbf{{Finding 1: dense retrieval beat BM25.}} Dense was higher on {n_met} of the 6 metrics. "
             f"The nDCG@10 gain was {sgn(m1)} (95\\% interval {ci_text(lo1, hi1)}), and MAP@100 went from {T['BM25']['MAP@100']:.3f} to {T['Dense']['MAP@100']:.3f}. ")
    elif v1 == "worse":
        s = (f"\\textbf{{Finding 1: BM25 beat dense retrieval.}} Dense was higher on only {n_met} of the 6 metrics. "
             f"The nDCG@10 change from BM25 to dense was {sgn(m1)} (95\\% interval {ci_text(lo1, hi1)}). ")
    else:
        s = (f"\\textbf{{Finding 1: BM25 and dense were not clearly different.}} Dense was higher on {n_met} of the 6 metrics, but the nDCG@10 "
             f"difference ({sgn(m1)}, 95\\% interval {ci_text(lo1, hi1)}) includes zero. ")
    s += (f"Per query, dense won {w1['B_wins']} times, BM25 won {w1['A_wins']} times and {w1['ties']} were ties. "
          f"P@5 and F1@10 look small because each query has only about {R['rel_per_query']:.2f} relevant passages on average, "
          "so these two metrics have a low ceiling; they are still useful for comparing methods.")
    f.append(s)
    # Finding 2
    m2, lo2, hi2 = B["Dense->RRF60"]
    v2 = verdict(lo2, hi2)
    mb, lob, hib = B["BM25->RRF60"]
    w2 = W["Dense_vs_RRF60"]
    word = {"better": "improved on", "worse": "was worse than", "unclear": "was not clearly different from"}[v2]
    s = (f"\\textbf{{Finding 2: plain RRF versus dense.}} Equal-weight RRF ($k{{=}}60$) {word} dense alone "
         f"(nDCG@10 change {sgn(m2)}, 95\\% interval {ci_text(lo2, hi2)}). Against BM25 the change was {sgn(mb)} "
         f"({ci_text(lob, hib)}). Dense won {w2['A_wins']} queries, RRF won {w2['B_wins']} and {w2['ties']} were ties. ")
    if v2 == "worse":
        s += "With equal weights, the weaker BM25 list pulls the merged ranking away from the stronger dense list."
    elif v2 == "better":
        s += "In this run the plain hybrid did help, which agrees with the earlier studies cited in Section~\\ref{sec:related}."
    f.append(s)
    # Finding 3
    ks = [n for n in T if n.startswith("RRF(k=")]
    ws = [n for n in T if n.startswith("wRRF")]
    al = [n for n in T if n.startswith("Score")]
    bk, bw, ba = (max(g, key=lambda n: T[n]["nDCG@10"]) for g in (ks, ws, al))
    mh, loh, hih = cv["boot_dense_to_heldout"]
    vh = verdict(loh, hih)
    hw = {"better": "a gain over dense that the interval supports", "worse": "a loss against dense",
          "unclear": "no clear difference from dense"}[vh]
    s = (f"\\textbf{{Finding 3: fusion settings matter.}} The best RRF $k$ was {bk.split('=')[1].rstrip(')')} (nDCG@10 {T[bk]['nDCG@10']:.3f}); "
         f"the best dense weight in weighted RRF was {bw.split('=')[1].rstrip(')')} ({T[bw]['nDCG@10']:.3f}); "
         f"the best score-fusion share was $\\alpha{{=}}{ba.split('=')[1].rstrip(')')}$ ({T[ba]['nDCG@10']:.3f}), against {T['Dense']['nDCG@10']:.3f} for dense alone. "
         "Because these best settings were picked on the same queries that are scored, they are optimistic. "
         f"The fair check picks $\\alpha$ on one random half of the queries and scores it on the other half. The values chosen were "
         f"{' and '.join(str(a) for a in cv['chosen_alphas'])}; the held-out nDCG@10 was {cv['heldout_nDCG@10']:.3f} against {cv['dense_nDCG@10']:.3f} for dense, "
         f"a change of {sgn(mh)} (95\\% interval {ci_text(loh, hih)}): {hw}.")
    f.append(s)
    # Finding 4
    S = R["bm25_sensitivity"]
    nd = {k: v["nDCG@10"] for k, v in S.items()}
    kb = max(nd, key=nd.get)
    default = nd["k1=1.5,b=0.75"]
    s = (f"\\textbf{{Finding 4: BM25 settings.}} Across {len(S)} $(k_1,b)$ settings, nDCG@10 stayed between {min(nd.values()):.3f} and {max(nd.values()):.3f}. "
         f"The best setting ({kb.replace(',', ', ').replace('k1', '$k_1$')}) gave {nd[kb]:.3f}, a difference of {sgn(nd[kb] - default)} from our default ({default:.3f}), "
         f"while dense reached {T['Dense']['nDCG@10']:.3f}. ")
    s += ("So the gap between BM25 and dense is not explained by untuned BM25 settings. " if T["Dense"]["nDCG@10"] - max(nd.values()) > 0.05 else
          "So BM25 settings can matter about as much as the method choice here. ")
    s += "We did not test the differences between BM25 settings for significance."
    f.append(s)
    # Finding 5
    G = R["groups"]
    order = sorted(G, key=lambda g: -G[g]["n"])
    big = [g for g in order if G[g]["n"] >= 20] or order   # tiny (smoke) runs have no group of 20
    dense_best = sum(G[g]["Dense"] >= max(G[g]["BM25"], G[g]["RRF(k=60)"]) - 1e-12 for g in G)
    gap = {g: G[g]["Dense"] - G[g]["BM25"] for g in big}
    gmax, gmin = max(gap, key=gap.get), min(gap, key=gap.get)
    small = [g for g in G if G[g]["n"] < 20]
    s = (f"\\textbf{{Finding 5: query types.}} Queries were grouped by their first word. Dense was best in {dense_best} of {len(G)} groups. "
         f"Among groups with at least 20 queries, the gap between dense and BM25 was largest for ``{tex(gmax)}'' ({sgn(gap[gmax])} nDCG@10, {G[gmax]['n']} queries) "
         f"and smallest for ``{tex(gmin)}'' ({sgn(gap[gmin])}, {G[gmin]['n']} queries). ")
    if small:
        s += "Groups with fewer than 20 queries (" + ", ".join(f"``{tex(g)}'' {G[g]['n']}" for g in small) + ") are only a hint."
    f.append(s)
    # Speed
    tm, e = R["timings"], R["environment"]
    lb, ld, lr = T["BM25"]["latency_ms"], T["Dense"]["latency_ms"], T["RRF(k=60)"]["latency_ms"]
    fast = "dense" if ld < lb else "BM25"
    s = (f"\\textbf{{Speed.}} Mean latency was {lb:.1f} ms per query for BM25 (CPU only, pure Python \\texttt{{rank-bm25}}), {ld:.1f} ms for dense search "
         f"(query encoding on the {tex(e.get('device'))} device plus an exact dot product over all passages) and {lr:.1f} ms for hybrid RRF, which needs both. "
         f"In this run {fast} search was faster per query. ")
    if tm.get("dense_encode_s"):
        s += f"Encoding the {num(R['n_passages'])} passages once took {secs(tm['dense_encode_s'])} on the {tex(e.get('device'))} device ({tm['dense_passages_per_s']:.0f} passages/s). "
    else:
        s += "The time to encode the passages was not recorded for this run. "
    s += "These timings depend on the machine and the implementation."
    f.append(s)
    return f, dict(v1=v1, v2=v2, vh=vh)


def discussion(R, v):
    T = R["table"]
    out = []
    if v["v1"] == "better":
        out.append("\\textbf{Why did dense retrieval do well?} NQ questions are written in natural language, and the passage that answers them often uses other words. "
                   "This is the vocabulary-mismatch case where meaning-based matching helps. Table~\\ref{tab:examples} lists the first queries where each method ranked the relevant passage higher. "
                   "BM25 still won on some queries; in those, both methods usually found the passage near the top.")
    else:
        out.append("\\textbf{Why were BM25 and dense so close?} In this run the dense model did not clearly beat BM25, so the vocabulary-mismatch advantage "
                   "expected from the course material was not seen on this subset. Table~\\ref{tab:examples} lists the first queries where each method ranked the relevant passage higher.")
    if v["v2"] == "worse":
        out.append("\\textbf{Why did equal-weight RRF lose to dense?} RRF only sees ranks. When the two lists disagree, a BM25 rank of 1 counts as much as a dense rank of 1, "
                   "even though dense is right more often here. Moving weight towards dense (weighted RRF and score fusion) is the natural fix, and the fusion table shows how far it goes.")
    elif v["v2"] == "better":
        out.append("\\textbf{Why did RRF help?} The two retrievers make different mistakes, and rank-based merging lets each one rescue the other. "
                   "This matches the reports on hybrid retrieval discussed in Section~\\ref{sec:related}.")
    else:
        out.append("\\textbf{RRF versus dense.} Equal-weight RRF was not clearly different from dense alone, so on this subset the extra cost of running BM25 as well did not pay off in a measurable way.")
    out.append("\\textbf{Link to the course.} The experiments use BM25 and probabilistic ranking, vector-space and semantic matching, the vocabulary-mismatch problem behind query expansion and relevance feedback, "
               "the Cranfield evaluation method with P, R, F, MAP, MRR and nDCG, and significance testing of system differences.")
    return out


def abstract_and_conclusion(R, v):
    T, B, cv, e = R["table"], R["boot"], R["cv_alpha"], R["environment"]
    mh, loh, hih = cv["boot_dense_to_heldout"]
    vb, vr, vh = v["v1"], v["v2"], v["vh"]
    sent1 = {"better": f"dense retrieval was clearly better than BM25 (nDCG@10 {T['Dense']['nDCG@10']:.3f} against {T['BM25']['nDCG@10']:.3f})",
             "worse": f"BM25 was better than dense retrieval (nDCG@10 {T['BM25']['nDCG@10']:.3f} against {T['Dense']['nDCG@10']:.3f})",
             "unclear": f"BM25 and dense retrieval were not clearly different (nDCG@10 {T['BM25']['nDCG@10']:.3f} and {T['Dense']['nDCG@10']:.3f})"}[vb]
    sent2 = {"better": f"equal-weight RRF ($k{{=}}60$) improved on dense alone ({T['RRF(k=60)']['nDCG@10']:.3f})",
             "worse": f"equal-weight RRF ($k{{=}}60$) did \\emph{{not}} beat dense alone ({T['RRF(k=60)']['nDCG@10']:.3f})",
             "unclear": f"equal-weight RRF ($k{{=}}60$) was not clearly different from dense alone ({T['RRF(k=60)']['nDCG@10']:.3f})"}[vr]
    sent3 = {"better": f"A score fusion weighted towards dense, with its weight chosen on held-out halves of the queries, gave a small gain over dense ({cv['heldout_nDCG@10']:.3f}, 95\\% interval {ci_text(loh, hih)}).",
             "worse": f"A score fusion with its weight chosen on held-out halves of the queries was worse than dense ({cv['heldout_nDCG@10']:.3f}).",
             "unclear": f"A score fusion with its weight chosen on held-out halves of the queries was not clearly different from dense ({cv['heldout_nDCG@10']:.3f}, 95\\% interval {ci_text(loh, hih)})."}[vh]
    hw = e.get("gpu_name") or e.get("cpu_model") or "unknown hardware"
    abstract = (
        "A RAG system is only as good as the passages it retrieves. Following our ideation proposal, we compare three retrievers on a fixed subset of the BEIR Natural Questions (NQ) data: "
        "BM25, a dense bi-encoder (all-MiniLM-L6-v2) and hybrid Reciprocal Rank Fusion (RRF). We add weighted RRF, score fusion, an RRF $k$ sweep, BM25 parameters and a split by query type, "
        "and we report P@5, R@10, F1@10, MRR@10, nDCG@10, MAP@100 and latency with a paired bootstrap test. "
        f"On {num(R['n_queries'])} queries and {num(R['n_passages'])} passages, {sent1}; {sent2}. {sent3} "
        f"All numbers in this report were produced by one run of the project code (run {tex(R['run_id'])}; dense encoding on {tex(e.get('device'))}: {tex(hw)}).")
    rq = {"better": "Yes. In this run equal-weight RRF improved on dense retrieval alone and on BM25 alone.",
          "worse": f"Not with equal weights. Equal-weight RRF ($k{{=}}60$) was better than BM25 alone ({B['BM25->RRF60'][0]:+.3f} nDCG@10) but worse than dense alone ({B['Dense->RRF60'][0]:+.3f}).",
          "unclear": "Not clearly. Equal-weight RRF was not clearly different from dense retrieval alone."}[vr]
    tail = {"better": "A score fusion tilted towards the dense ranking, with its weight chosen on held-out queries, gave a small gain over dense alone.",
            "worse": "A fusion tilted towards the dense ranking, with its weight chosen on held-out queries, did better than equal-weight RRF.",
            "unclear": "A fusion tilted towards the dense ranking, with its weight chosen on held-out queries, did better than equal-weight RRF."}[vh]
    if vh == "unclear":
        tail = "A score fusion with its weight chosen on held-out queries was not clearly different from dense alone."
    if vh == "worse":
        tail = "A score fusion with its weight chosen on held-out queries was worse than dense alone."
    concl = (f"Our research question from the ideation stage was whether hybrid retrieval (BM25 + dense, fused with RRF) improves effectiveness compared with either method alone. {rq} {tail} "
             "The earlier studies we build on report hybrid BM25 as strong on text-and-table and conversational benchmarks \\cite{t2ragbench,alushi}; they used other tasks and systems, "
             "so our result does not contradict them, but it shows that on Natural Questions the gain from hybrid retrieval depends on how the two rankings are fused. "
             "The practical lesson is that hybrid is not automatically better: fusion settings should be tuned on separate queries and checked with a significance test.")
    return abstract, concl


# ------------------------------------------------------------------ figures
def figures(R, fig_dir):
    T, G = R["table"], R["groups"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    # metrics
    names, labs = ["BM25", "Dense", "RRF(k=60)"], ["BM25", "Dense", "RRF (k=60)"]
    fig, ax = plt.subplots(figsize=(6.2, 3.0)); w = .26; x = np.arange(6)
    for i, n in enumerate(names):
        v = [T[n][m] for m in M6]
        ax.bar(x + (i - 1) * w, v, w, label=labs[i])
        for j in range(6):
            ax.text(x[j] + (i - 1) * w, v[j] + .012, f"{v[j]:.2f}", ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(["P@5", "R@10", "F1@10", "MRR@10", "nDCG@10", "MAP@100"])
    ax.set_ylim(0, 1.2); ax.set_ylabel("score"); ax.legend(loc="upper center", ncol=3, frameon=False); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(fig_dir / "fig_metrics.pdf"); plt.close()
    # fusion
    fig, axs = plt.subplots(1, 3, figsize=(8, 2.6), sharey=True)
    bm, de = T["BM25"]["nDCG@10"], T["Dense"]["nDCG@10"]

    def base(a):
        a.axhline(bm, ls="--", c="gray", lw=.9); a.axhline(de, ls=":", c="k", lw=.9); a.grid(alpha=.3)
    for a, pre, ttl, xl in ((axs[0], "RRF(k=", "(a) RRF, k sweep", "RRF k"), (axs[1], "wRRF(w=", "(b) weighted RRF", "dense weight w (k=60)"), (axs[2], "Score(a=", "(c) score fusion", "alpha (dense share)")):
        base(a)
        names_ = [n for n in T if n.startswith(pre)]
        xs = [float(n.split("=")[1].rstrip(")")) for n in names_]
        a.plot(range(len(xs)), [T[n]["nDCG@10"] for n in names_], "o-")
        a.set_xticks(range(len(xs))); a.set_xticklabels([f"{v:g}" for v in xs], fontsize=6, rotation=0 if len(xs) < 8 else 45)
        a.set_xlabel(xl); a.set_title(ttl, fontsize=9)
    axs[0].set_ylabel("nDCG@10")
    axs[2].text(0.3, bm + .006, "BM25", fontsize=7, color="gray"); axs[2].text(0.3, de + .006, "Dense", fontsize=7)
    plt.tight_layout(); plt.savefig(fig_dir / "fig_fusion.pdf"); plt.close()
    # groups
    order = sorted(G, key=lambda g: -G[g]["n"])
    fig, ax = plt.subplots(figsize=(6.2, 2.8)); x = np.arange(len(order)); w = .26
    for i, (n, lab) in enumerate((("BM25", "BM25"), ("Dense", "Dense"), ("RRF(k=60)", "RRF (k=60)"))):
        ax.bar(x + (i - 1) * w, [G[g][n] for g in order], w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"{g}\n(n={G[g]['n']})" for g in order], fontsize=7)
    lo = min(G[g][n] for g in G for n in ("BM25", "Dense", "RRF(k=60)"))
    ax.set_ylim(max(0, lo - .1), 1.08); ax.set_ylabel("nDCG@10"); ax.legend(loc="upper center", ncol=3, frameon=False); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(fig_dir / "fig_groups.pdf"); plt.close()


def summary_md(R):
    T, e, t = R["table"], R["environment"], R["timings"]
    lines = [f"# Results summary (run `{R['run_id']}`)", "",
             f"{R['n_queries']} queries, {R['n_passages']} passages, seed {R['seed']}, dense device: {e.get('device')} "
             f"({e.get('gpu_name') or e.get('cpu_model')}). Written by `report/build_report_data.py` from `results.json`.", "",
             "| Method | " + " | ".join(M6) + " | ms/query |", "|---|" + "---|" * (len(M6) + 1)]
    for n in ("BM25", "Dense", "RRF(k=60)"):
        r = T[n]
        lines.append(f"| {n} | " + " | ".join(f"{r[m]:.3f}" for m in M6) + f" | {r['latency_ms']:.1f} |")
    lines += ["", "All settings and tests are in `results.json` and in the report."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ main
def build(R, gen):
    T, e, t = R["table"], R["environment"], R["timings"]
    gen = Path(gen)
    smoke = R.get("smoke_test")
    macros = {
        "NQueries": num(R["n_queries"]), "NPassages": num(R["n_passages"]), "CorpusTotal": num(R["corpus_total"]),
        "RelPerQuery": f"{R['rel_per_query']:.2f}", "AvgWords": f"{R['avg_words']:.2f}", "Seed": R["seed"], "ModelName": tex(R["model"]),
        "RunID": tex(R["run_id"]), "RunDevice": tex(e.get("device")), "RunDate": tex(R.get("created")),
        "BMndcg": f3(T["BM25"]["nDCG@10"]), "DNndcg": f3(T["Dense"]["nDCG@10"]), "RRFndcg": f3(T["RRF(k=60)"]["nDCG@10"]),
        "BMmap": f3(T["BM25"]["MAP@100"]), "DNmap": f3(T["Dense"]["MAP@100"]), "RRFmap": f3(T["RRF(k=60)"]["MAP@100"]),
        "BMlat": f"{T['BM25']['latency_ms']:.1f}", "DNlat": f"{T['Dense']['latency_ms']:.1f}",
    }
    write(gen / "numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    for name, fn in (("table_main", table_main), ("table_fusion", table_fusion), ("table_boot", table_boot), ("table_sens", table_sens),
                     ("table_groups", table_groups), ("table_examples", table_examples), ("table_env", table_env),
                     ("table_timing", table_timing), ("table_full", table_full)):
        write(gen / f"{name}.tex", fn(R) + "\n")
    f, v = findings(R)
    write(gen / "findings.tex", "\n\n".join(f) + "\n")
    write(gen / "discussion_auto.tex", "\n\n".join(discussion(R, v)) + "\n")
    ab, co = abstract_and_conclusion(R, v)
    write(gen / "abstract.tex", ab + "\n")
    write(gen / "conclusion.tex", co + "\n")
    banner = ("\\textbf{Note: this report was built from a smoke-test run (tiny subset). Run the full experiment before using these numbers.}\n"
              if smoke else "")
    write(gen / "banner.tex", banner)
    figures(R, gen / "figures")
    write(ROOT / "results" / "SUMMARY.md", summary_md(R))
    sys.path.insert(0, str(HERE / "assets"))
    import fig_pipe
    fig_pipe.make(R["n_queries"], R["n_passages"], gen / "figures" / "fig_pipe.pdf")
    return macros


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="results folder of one run (default: results/LATEST)")
    ap.add_argument("--out", default=str(HERE / "generated"))
    a = ap.parse_args()
    run = Path(a.run) if a.run else ROOT / "results" / (ROOT / "results" / "LATEST").read_text().strip()
    R = json.loads((run / "results.json").read_text(encoding="utf-8"))
    build(R, a.out)
    print(f"report pieces written to {a.out} from {run}")


if __name__ == "__main__":
    main()
