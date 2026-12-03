import numpy as np
from rag_utils import *
rng=np.random.default_rng(0)
N,Q,D=300,40,16
doc_ids=[f"d{i}" for i in range(N)]; qids=[f"q{i}" for i in range(Q)]
docs=rng.normal(size=(N,D)); docs/=np.linalg.norm(docs,axis=1,keepdims=True)
# query i is close to doc i
qe=docs[:Q]+0.3*rng.normal(size=(Q,D)); qe/=np.linalg.norm(qe,axis=1,keepdims=True)
qrels={q:{f"d{i}"} for i,q in enumerate(qids)}
drun,dsc=dense_rank(docs,qe,doc_ids,qids)
assert drun["q0"][0]=="d0" or "d0" in drun["q0"][:5]
assert all(len(v)==100 for v in drun.values())
# fake bm25 = noisy version of the truth
brun={q:[f"d{i}"]+[x for x in doc_ids if x!=f"d{i}"][:99] if i%2==0 else doc_ids[50:150] for i,q in enumerate(qids)}
bsc={q:{d:float(100-j) for j,d in enumerate(r)} for q,r in brun.items()}
res=fusion_experiments(qrels,brun,bsc,drun,dsc)
print(len(res),"variants")
for n in ("BM25","Dense","RRF(k=60)","wRRF(w=2)","Score(a=0.5)"): print(n,{k:round(v,3) for k,v in res[n][0].items()})
assert "RRF(k=1)" in res and "wRRF(w=4)" in res and "Score(a=1.0)" in res
# alpha=1 must equal dense ordering quality; alpha=0 equals bm25
assert abs(res["Score(a=1.0)"][0]["NDCG@10"]-res["Dense"][0]["NDCG@10"])<1e-9
assert abs(res["Score(a=0.0)"][0]["NDCG@10"]-res["BM25"][0]["NDCG@10"])<1e-9
g=query_groups({"a":"what is 5 plus 2","b":"who sang the song about the long road to nowhere"})
assert g["has_digit"]==["a"] and g["long(>5w)"]==["b"] and g["short(<=5w)"]==["a"]
wl=win_loss(res["BM25"][1],res["Dense"][1]); assert sum(wl.values())==Q; print(wl)
a=[v["NDCG@10"] for v in res["BM25"][1].values()]; b=[v["NDCG@10"] for v in res["RRF(k=60)"][1].values()]
print(paired_bootstrap(a,b))
print("STEP2 TESTS PASSED")
