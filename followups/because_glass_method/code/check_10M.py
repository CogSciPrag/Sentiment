"""Her 10M words (first 632,401 sentences): counts and means vs her paper, with pobj_hedon computed two ways:
(a) lexicon lookup (the replication; unknown words get no score);
(b) emulating her notebook's defaultdict: every token scored by get_hedon_sent is added to hedon_dict with 0.0, so a
    pobj lemma not in the lexicon gets 0.0 if it has appeared (lower-cased) in any clause scored so far. Here 'scored so
    far' = all tokens of the sentences up to and including the current one (her loop also scores every verb clause)."""
import gzip, sys, csv, glob, json, os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))   # repository root
sys.path.insert(0, REPO + "/glass_replication"); sys.path.insert(0, REPO)
import numpy as np, pandas as pd
import math
import glass_pipeline as G
CUT = 632401; CH = 50000
CF = ["sentence", "subreddit", "sconj", "main_clause", "subor_clause", "pobj", "pobj_ont", "pobj_hedon", "main_clause_hedon", "subor_clause_hedon"]
sents = []
with gzip.open(sys.argv[1], "rb") as fh:
    for i, l in enumerate(fh):
        if i >= CUT: break
        sents.append(l.decode("utf-8", "surrogatepass")[:-1])
rows = []
for ci in range(0, CUT // CH + 1):
    D = pd.read_csv(f"{sys.argv[2]}/chunk_{ci:05d}.tsv", sep="\t", names=CF, header=None, keep_default_na=False, na_values=[""], dtype=str, engine="python")
    # line index of each row: rows are in line order; match sentences sequentially within the chunk
    j = ci * CH; idx = []
    for s in D.sentence:
        while j < min((ci + 1) * CH, len(sents) if ci == CUT // CH else (ci + 1) * CH) and sents[j] != s: j += 1
        idx.append(j); j += 1
    D["line"] = idx; rows.append(D)
D = pd.concat(rows, ignore_index=True); D = D[D.line < CUT].copy()
EXC = ["’", "‘", "“", "”", "´", "—", "-", "–", "–", "–", "―", "é", ":", ".", "…", "\t", "\n"]
keep = lambda s: all(ord(c) < 128 for c in "".join(c for c in str(s) if c not in EXC))
D = D[D.sentence.map(keep)].copy()
for c in ["main_clause_hedon", "subor_clause_hedon", "pobj_hedon"]: D[c] = pd.to_numeric(D[c], errors="coerce")
# (b) emulate the defaultdict: first line at which each lower-cased token appears
first_seen = {}
tok = G.nlp.tokenizer
for i, s in enumerate(sents):
    for t in tok(s):
        w = str(t).lower()
        if w not in first_seen: first_seen[w] = i
def polluted(row):
    p = row.pobj
    if not isinstance(p, str) or p == "": return np.nan
    if p in G.LEXICON: return G.hedon_dict[p]
    return 0.0 if first_seen.get(p, 10**9) <= row.line else np.nan
D["pobj_hedon_defaultdict"] = D.apply(polluted, axis=1)
B = D.sconj == "because"
def cmp(col):
    a, b = D.loc[B, col].dropna(), D.loc[~B, col].dropna(); sp = math.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var())/(len(a)+len(b)-2)); t = (a.mean()-b.mean())/(sp*math.sqrt(1/len(a)+1/len(b))); p = math.erfc(abs(t)/math.sqrt(2))  # Student's t; df > 10,000 so the normal tail is exact to 3 digits
    return f"{col}: because {a.mean():.2f} (n={len(a)}) vs others {b.mean():.2f} (n={len(b)}), t={t:.2f}, p={p:.2g}"
print(json.dumps(dict(sentences=CUT, rows=len(D), because=int(B.sum()), because_of=int((B & D.pobj.notna()).sum()))))
for c in ["main_clause_hedon", "subor_clause_hedon", "pobj_hedon", "pobj_hedon_defaultdict"]: print(cmp(c))
z = D.pobj_hedon_defaultdict == 0
print("pobj zeros under defaultdict:", int((z & B).sum()), "of", int((B & D.pobj_hedon_defaultdict.notna()).sum()), "because;", int((z & ~B).sum()), "of", int((~B & D.pobj_hedon_defaultdict.notna()).sum()), "others")
print("examples of zeroed because-of objects:", D.loc[z & B, "pobj"].value_counts().head(12).to_dict())
