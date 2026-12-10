import csv, io, re, sys, numpy as np, pandas as pd
from causesent import config, scoring as SL
W = config.WORK
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower().replace("</s>", "").replace("<s>", ""))
kwic = {}
for part in open(W / "coca_prepared.txt", encoding="utf-8").read().split("### FILE ")[1:]:
    name, body = part.split("\n", 1)
    rows = list(csv.reader(io.StringIO(body)))
    start = next(i for i, r in enumerate(rows) if r[:1] == ["Reference"]) + 1
    kwic[name.strip().replace(".csv", "")] = rows[start:]
genre = lambda ref: ref.split()[1] if len(ref.split()) > 1 else "?"
# items
SL.COLS = set(SL.COLS) | {"line", "sentence", "anchor"}
T0, B0 = SL.load_records()
T0 = T0[T0.corpus == "coca"].copy(); B0 = B0[B0.corpus == "coca"].copy()
def ref_item(r):
    rows = kwic.get(r["sample"]); li = int(r["line"])
    return rows[li][0] if rows is not None and li < len(rows) else ""
T0["reference"] = [ref_item(r) for _, r in T0.iterrows()]
# baseline: match sentence to KWIC rows of its anchor file
idx = {}
for name, rows in kwic.items():
    if "BASELINE" not in name: continue
    idx[name] = [(norm(r[1] + r[2] + r[3]), r[0]) for r in rows if len(r) >= 4]
print("baseline samples:", sorted(B0["sample"].unique())[:20])
def ref_base(r):
    cands = idx.get(str(r["anchor"]).replace(".csv", ""), [])
    s = norm(r["sentence"])
    hits = {ref for t, ref in cands if s and (s in t or t in s)}
    if len(hits) == 1: return hits.pop()
    if not hits:
        # fall back: longest-overlap on a 40-char core of the sentence
        core = s[len(s)//4: len(s)//4 + 40]
        hits = {ref for t, ref in cands if core and core in t}
        if len(hits) == 1: return hits.pop()
    gs = {genre(h) for h in hits}
    return ("AMBIG:" + gs.pop()) if len(gs) == 1 else ""
B0["reference"] = [ref_base(r) for _, r in B0.iterrows()]
T0.to_pickle("T0_coca.pkl"); B0.to_pickle("B0_coca.pkl")
print("item refs missing:", (T0.reference == "").sum(), "of", len(T0))
print("baseline refs missing:", (B0.reference == "").sum(), "of", len(B0), "| ambiguous-but-same-genre:", B0.reference.str.startswith("AMBIG").sum())
