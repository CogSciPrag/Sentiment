"""Compare the batched/cached run with her per-sentence calls (full pipeline incl. NER) on the first N sentences."""
import gzip, sys, time, json, importlib, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sconj_month as M
G = M.G; raw = M.raw
N = int(sys.argv[2]); sents = []
with gzip.open(sys.argv[1], "rb") as fh:
    for i, l in enumerate(fh):
        if i >= N: break
        sents.append(l.decode("utf-8", "surrogatepass")[:-1])
t0 = time.time(); a = []
with raw.select_pipes(disable=["ner"]):
    for s, doc in zip(sents, raw.pipe(sents, batch_size=512)):
        M.C.d = {s: doc}; a.append(M.row_for(s))
t1 = time.time()
M.C.d = {}; G.nlp = raw     # her original: every call parses with the full pipeline
b = [M.row_for(s) for s in sents]
t2 = time.time()
same = sum(json.dumps(x, sort_keys=True, default=str) == json.dumps(y, sort_keys=True, default=str) for x, y in zip(a, b))
print(f"{N} sentences: identical rows {same}/{N}; rows {sum(x is not None for x in a)}; batched {t1-t0:.1f}s, original {t2-t1:.1f}s")
