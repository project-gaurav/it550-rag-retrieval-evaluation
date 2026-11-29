import math
from rag_utils import *
from rank_bm25 import BM25Okapi

# metrics: hand-computed
ranked=["a","b","c","d","e","f"]; rel={"c","f"}
assert precision_at_k(ranked,rel,5)==1/5
assert recall_at_k(ranked,rel,10)==1.0
assert reciprocal_rank(ranked,rel)==1/3
dcg=1/math.log2(4)+1/math.log2(7); ideal=1/math.log2(2)+1/math.log2(3)
assert abs(ndcg_at_k(ranked,rel,10)-dcg/ideal)<1e-12
assert ndcg_at_k(["c","f"],rel,10)==1.0          # perfect ranking
assert evaluate_query(["x"],{"y"})["MRR"]==0.0   # miss

# RRF: hand computed, k=60. d1: 1/61+1/62 ; d2: 1/62+1/61 ; d3: 1/63
out=rrf([["d1","d2","d3"],["d2","d1"]],k=60)
assert out[2]=="d3" and set(out[:2])=={"d1","d2"}
# doc ranked 1 in only one list vs rank 2 in both
out=rrf([["x","y"],["z","y"]],k=60); assert out[0]=="y"
# weighted: all weight on list 2
assert rrf([["a","b"],["b","a"]],weights=[0,1])[0]=="b"

# score fusion
f=score_fusion({"a":10,"b":5},{"b":0.9,"c":0.1},alpha=0.5)
assert f[0]=="b" or f[0]=="a"
assert score_fusion({"a":1,"b":0},{"a":1,"b":0},alpha=0.3)[0]=="a"
assert score_fusion({"a":3},{"a":3})==["a"]      # constant scores no crash

# bootstrap
m,lo,hi=paired_bootstrap([0]*50,[1]*50); assert m==1 and lo==1 and hi==1
m,lo,hi=paired_bootstrap([0.5]*40,[0.5]*40); assert m==0 and lo==0

# BM25 smoke test on toy corpus
docs={"d1":"minority interest is part of enterprise value of a company",
      "d2":"the cat sat on the mat","d3":"associate company and minority stake",
      "d4":"football world cup results","d5":"how to bake bread at home"}
ids=list(docs); bm=BM25Okapi([tokenize(docs[i]) for i in ids])
s=bm.get_scores(tokenize("what is minority interest in a company"))
top=[ids[i] for i in s.argsort()[::-1]]
assert top[0]=="d1", top
r,_=evaluate_run({"q1":top},{"q1":{"d1"}}); assert r["MRR"]==1.0
print("ALL TESTS PASSED")
