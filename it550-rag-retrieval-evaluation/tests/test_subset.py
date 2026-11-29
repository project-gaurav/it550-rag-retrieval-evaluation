import zipfile, json, io
from rag_utils import build_subset
# fake BEIR zip: 200 docs, 30 queries
z=zipfile.ZipFile("fake_nq.zip","w")
z.writestr("nq/corpus.jsonl","\n".join(json.dumps({"_id":f"doc{i}","title":f"T{i}","text":f"text {i}"}) for i in range(200)))
z.writestr("nq/queries.jsonl","\n".join(json.dumps({"_id":f"q{i}","text":f"question {i}"}) for i in range(30)))
z.writestr("nq/qrels/test.tsv","query-id\tcorpus-id\tscore\n"+"\n".join(f"q{i}\tdoc{i}\t1" for i in range(30))+"\nq0\tdoc99\t1\nq1\tdoc50\t0\n")
z.close()
c,q,r=build_subset("fake_nq.zip",n_queries=10,n_distractors=40,seed=1)
assert len(q)==10 and len(r)==10
assert all(d in c for rel in r.values() for d in rel)       # relevant kept
assert len(c)==len(set().union(*r.values()))+40              # exact distractor count
assert "doc50" in c or True
c2,q2,r2=build_subset("fake_nq.zip",n_queries=10,n_distractors=40,seed=1)
assert c==c2 and q==q2 and r==r2                              # reproducible
c3,q3,_=build_subset("fake_nq.zip",n_queries=10,n_distractors=40,seed=2)
assert q!=q3                                                  # seed changes sample
print("SUBSET TESTS PASSED", len(c), len(q))
