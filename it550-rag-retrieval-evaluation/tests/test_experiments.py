import numpy as np, random
from ir_experiments import *
rng=random.Random(1); words=[f'w{i}' for i in range(300)]
corpus={f'd{i}':' '.join(rng.sample(words,20)) for i in range(400)}
queries={};qrels={}
for j in range(40):
    d=f'd{rng.randrange(400)}'; qs=' '.join(['who']+corpus[d].split()[:6]); queries[f'q{j}']=qs; qrels[f'q{j}']={d}
dim=32; vocab={w:np.random.default_rng(i).normal(size=dim) for i,w in enumerate(words+['who'])}
def enc(t):
    v=sum(vocab[w] for w in t.split()); return v/np.linalg.norm(v)
doc_emb=np.stack([enc(corpus[d]) for d in corpus])
out=full_experiments(corpus,queries,qrels,doc_emb,enc)
print_report(out)
import json; json.dumps(out)
# metric hand-check
m=metrics(['a','b','c'],{'b'}); assert abs(m['MRR@10']-0.5)<1e-9 and abs(m['MAP@100']-0.5)<1e-9 and abs(m['R@10']-1)<1e-9
assert abs(m['F1@10']-2*0.1*1/(1.1))<1e-9
print('EXPERIMENT TESTS PASSED')
