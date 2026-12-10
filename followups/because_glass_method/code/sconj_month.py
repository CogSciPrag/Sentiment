"""Glass's 'because' method (get_sconj + get_hedon_sent + get_hedon_word, her code via glass_replication/glass_pipeline.py,
unchanged) on every sentence of the month. Speed-ups that leave the output unchanged: sentences are parsed in batches with
nlp.pipe and her functions get the stored parse for each string (her code re-parses the same string several times);
the NER component is not run (her functions use only POS tags, dependencies and lemmas).
Usage: python sconj_month.py SENTENCES.txt.gz OUTDIR SHARD NSHARDS     (resumable: one file per chunk of 50,000 lines)"""
import gzip, os, sys, csv, io
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))   # repository root
sys.path.insert(0, REPO + "/glass_replication"); sys.path.insert(0, REPO)
import glass_pipeline as G
raw = G.nlp
CF = ["sentence", "subreddit", "sconj", "main_clause", "subor_clause", "pobj", "pobj_ont", "pobj_hedon", "main_clause_hedon", "subor_clause_hedon"]
class Cached:
    def __init__(self): self.d = {}
    def __call__(self, t):
        doc = self.d.get(t)
        return doc if doc is not None else raw(t)
    def __getattr__(self, a): return getattr(raw, a)
C = Cached(); G.nlp = C
def row_for(sent):
    info = G.get_sconj(sent)
    if not info: return None
    d0 = info; d0["subreddit"] = "askreddit"; d0["sentence"] = sent
    d0["main_clause_hedon"] = G.get_hedon_sent(info["main_clause"])
    d0["subor_clause_hedon"] = G.get_hedon_sent(info["subor_clause"])
    d0["pobj_hedon"] = G.get_hedon_word(info["pobj"])
    return d0
def run(src, outdir, shard, nshards, CH=50000, limit=None):
    os.makedirs(outdir, exist_ok=True)
    buf = []; ci = 0
    def flush(buf, ci):
        fn = os.path.join(outdir, f"chunk_{ci:05d}.tsv")
        if os.path.exists(fn): return
        with raw.select_pipes(disable=["ner"]):
            docs = raw.pipe(buf, batch_size=512)
            out = io.StringIO(newline=""); w = csv.DictWriter(out, CF, delimiter="\t")
            for s, doc in zip(buf, docs):
                C.d = {s: doc}
                r = row_for(s)
                if r: w.writerow(r)
        open(fn + ".tmp", "w", newline="").write(out.getvalue()); os.replace(fn + ".tmp", fn)
        print(f"chunk {ci} done", flush=True)
    with gzip.open(src, "rb") as fh:
        for li, rawline in enumerate(fh):
            if limit and li >= limit: break
            if (li // CH) % nshards != shard: continue
            buf.append(rawline.decode("utf-8", "surrogatepass")[:-1])
            if len(buf) == CH:
                flush(buf, li // CH); buf = []
        if buf: flush(buf, (li // CH) if not limit else (limit - 1) // CH)
if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
