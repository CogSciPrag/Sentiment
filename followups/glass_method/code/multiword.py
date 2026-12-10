"""LABELLED ADAPTATION of Glass's cause method for multiword verbs (not her method).
Input: her verb rows (verb_month.py output). A row counts for an item when its single VERB token (her rule) has the
item's particle/preposition; the clause string is re-parsed (the same string her get_verb parsed, so the same parse).
Effect scored as in her direct-object measure, as one word (lemma, Hedonometer, no 4-6 band):
  lead to, result in, contribute to, account for, succeed in: object of the preposition (pobj child of the prep on the verb)
  give rise to: 'rise' as object + 'to' on the verb or on 'rise' -> its object
  make a difference to: 'difference' as object + 'to' -> its object
  bring about: 'about' as particle -> the verb's direct object; 'about' as preposition right after the verb -> its object
  result from, stem from, arise from, depend on: effect on the left -> the verb's own subject (nsubj/nsubjpass child; her
             nsubj column is the last subject anywhere in the clause, e.g. 'family' in 'stems from my family being poor')
  lead to, contribute to, result in, account for: rows where the verb also has a direct object are left out ('lead me to')
  make sure: 'sure' among the verb's dependents -> her own clausal-complement column (ccomp_hedon: the that-clause, her
             sentence measure with the 4-6 band); rows without a ccomp have no score
Usage: python multiword.py OUT.tsv DIR [DIR ...]"""
import os, sys, glob, csv, re
sys.path.insert(0, os.environ["GR"] + "/glass_replication"); sys.path.insert(0, os.environ["GR"])
import pandas as pd, numpy as np
import glass_pipeline as G
VF = ["verb","trans_intrans","clause","subreddit","clause_hedon","dobj","dobj_ont","nsubj","nsubj_ont","ccomp","ccomp_hedon","nsubj_hedon","dobj_hedon"]
CAND = {"lead": r"\bto\b", "result": r"\b(in|from)\b", "contribute": r"\bto\b", "account": r"\bfor\b", "succeed": r"\bin\b",
        "give": r"\brise\b", "make": r"\b(difference|sure)\b", "bring": r"\babout\b", "stem": r"\bfrom\b", "arise": r"\bfrom\b",
        "depend": r"\bon\b"}
def pobj_of(prep):
    for c in prep.children:
        if c.dep_ == "pobj": return c
def find(doc, v):
    L = v.lemma_.lower(); kids = list(v.children)
    preps = {c.lower_: c for c in kids if c.dep_ in ("prep", "dative", "agent")}
    has_dobj = any(c.dep_ == "dobj" for c in kids)
    if L in ("lead", "contribute", "result", "account") and has_dobj and "from" not in preps:
        return None                                  # 'lead me to', 'contribute money to': not the intransitive item
    if L in ("lead", "contribute") and "to" in preps: return "lead to" if L == "lead" else "contribute to", "pobj", pobj_of(preps["to"])
    if L == "result" and "in" in preps: return "result in", "pobj", pobj_of(preps["in"])
    if L == "account" and "for" in preps: return "account for", "pobj", pobj_of(preps["for"])
    if L == "succeed" and "in" in preps: return "succeed in", "pobj", pobj_of(preps["in"])
    if L in ("result", "stem", "arise") and "from" in preps: return L + " from", "nsubj", None
    if L == "depend" and "on" in preps: return "depend on", "nsubj", None
    for o in kids:
        if o.dep_ == "dobj" and o.lemma_.lower() in ("rise", "difference") and L in ("give", "make"):
            to = preps.get("to") or next((c for c in o.children if c.dep_ == "prep" and c.lower_ == "to"), None)
            if to is not None: return ("give rise to" if L == "give" else "make a difference to"), "pobj", pobj_of(to)
    if L == "bring":
        if any(c.dep_ == "prt" and c.lower_ == "about" for c in kids):
            return "bring about", "pobj", next((c for c in kids if c.dep_ == "dobj"), None)
        ab = preps.get("about")
        if ab is not None and ab.i == v.i + 1: return "bring about", "pobj", pobj_of(ab)
    if L == "make" and any(c.lower_ == "sure" for c in kids): return "make sure", "ccomp", None
    return None
def run(dirs):
    out = []
    files = sorted(f for d in dirs for f in glob.glob(d + "/chunk_*.tsv"))
    for f in files:
        D = pd.read_csv(f, sep="\t", names=VF, header=None, quoting=csv.QUOTE_MINIMAL, keep_default_na=False, na_values=[""],
                        dtype={"verb": str, "clause": str, "dobj": str, "nsubj": str, "ccomp": str}, engine="python")
        for c in ("clause_hedon", "ccomp_hedon", "nsubj_hedon", "dobj_hedon"): D[c] = pd.to_numeric(D[c], errors="coerce")
        D = D[D.verb.isin(CAND)]
        D = D[[bool(re.search(CAND[v], str(c), re.I)) for v, c in zip(D.verb, D.clause)]]
        for r in D.itertuples():
            doc = G.nlp(r.clause)
            vs = [t for t in doc if t.pos_ == "VERB" and t.lemma_.isalpha()]
            if len(vs) != 1: continue                       # cannot happen for her rows; kept as a guard
            hit = find(doc, vs[0])
            if not hit: continue
            item, kind, tok = hit
            if kind == "pobj":
                w = tok.lemma_.lower() if tok is not None else ""; score = G.get_hedon_word(w) if w else np.nan
                score = float(score) if score == score else np.nan
            elif kind == "nsubj":
                su = next((c for c in vs[0].children if c.dep_ in ("nsubj", "nsubjpass")), None)
                w = su.lemma_.lower() if su is not None else ""; score = G.get_hedon_word(w) if w else np.nan
                score = float(score) if score == score else np.nan
            else: w, score = r.ccomp, r.ccomp_hedon
            out.append(dict(item=item, measure=kind, effect=w, score=score, verb=r.verb, clause=r.clause, src=os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)))
    return pd.DataFrame(out)
if __name__ == "__main__":
    R = run(sys.argv[2:]); R.to_csv(sys.argv[1], sep="\t", index=False)
    print(R.groupby("item").score.agg(["size", "count", "mean"]).round(3))
