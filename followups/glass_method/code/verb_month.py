"""Glass's (2023) CAUSE method (her get_clauses + get_verb + get_hedon_word/get_hedon_sent, unchanged, from
glass_replication/glass_pipeline.py) on the month's sentences that contain a target verb form.
Speed-ups that leave the output unchanged: sentences and clauses are parsed in batches with nlp.pipe and her functions
receive the stored parse for each string; NER is skipped (her functions use only POS tags, dependencies, lemmas).
Only the verb rows are produced (her get_sconj rows for the whole month already exist: because_glass_method/rows).
Usage: python verb_month.py SENTENCES.txt OUTDIR SHARD NSHARDS     (resumable: one file per chunk)"""
import os, sys, csv, io, string
sys.path.insert(0, os.environ["GR"] + "/glass_replication"); sys.path.insert(0, os.environ["GR"])
import glass_pipeline as G
raw = G.nlp
VF = ["verb", "trans_intrans", "clause", "subreddit", "clause_hedon", "dobj", "dobj_ont", "nsubj", "nsubj_ont",
      "ccomp", "ccomp_hedon", "nsubj_hedon", "dobj_hedon"]
class Cached:
    def __init__(self): self.d = {}
    def __call__(self, t):
        doc = self.d.get(t)
        return doc if doc is not None else raw(t)
    def __getattr__(self, a): return getattr(raw, a)
C = Cached(); G.nlp = C
P = str.maketrans('', '', string.punctuation)
def rows_for_batch(sents, fast=True):
    out = []
    if fast:
        C.d = {s: d for s, d in zip(sents, raw.pipe(sents, disable=["ner"], batch_size=256))}
    cl = [[c for c in G.get_clauses(s) if len(c.translate(P).split(" ")) >= 3] for s in sents]
    if fast:
        uniq = list(dict.fromkeys(c for cs in cl for c in cs if c not in C.d))
        C.d.update({c: d for c, d in zip(uniq, raw.pipe(uniq, disable=["ner"], batch_size=256))})
    for cs in cl:
        for clause in cs:
            vi = G.get_verb(clause)
            if vi:
                d1 = vi; d1["subreddit"] = "askreddit"; d1["clause"] = clause
                d1["nsubj_hedon"] = G.get_hedon_word(vi["nsubj"]); d1["dobj_hedon"] = G.get_hedon_word(vi["dobj"])
                d1["ccomp_hedon"] = G.get_hedon_sent(vi["ccomp"]); d1["clause_hedon"] = G.get_hedon_sent(clause)
                out.append(d1)
    C.d = {}
    return out
def write(rows, fn):
    b = io.StringIO(newline=""); w = csv.DictWriter(b, VF, delimiter="\t")
    for r in rows: w.writerow(r)
    open(fn + ".tmp", "w", newline="").write(b.getvalue()); os.replace(fn + ".tmp", fn)
if __name__ == "__main__":
    src, outdir, shard, nsh = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(outdir, exist_ok=True)
    sents = open(src, encoding="utf-8", newline="\n").read().split("\n")[:-1]
    CH = 5000
    for ci, c0 in enumerate(range(0, len(sents), CH)):
        if ci % nsh != shard: continue
        fn = os.path.join(outdir, f"chunk_{ci:05d}.tsv")
        if os.path.exists(fn): continue
        rows = []
        for b0 in range(c0, min(c0 + CH, len(sents)), 1000):
            rows += rows_for_batch(sents[b0:min(b0 + 1000, c0 + CH)])
        write(rows, fn); print(f"chunk {ci} done", flush=True)
