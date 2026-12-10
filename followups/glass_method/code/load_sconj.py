import glob, csv, os, pandas as pd
CF = ["sentence","subreddit","sconj","main_clause","subor_clause","pobj","pobj_ont","pobj_hedon","main_clause_hedon","subor_clause_hedon"]
EXC = ["’","‘","“","”","´","—","-","–","―","é",":",".","…","\t","\n"]
def keep(s):
    s = "".join(c for c in str(s) if c not in EXC); return all(ord(c) < 128 for c in s)
def load():
    fs = sorted(glob.glob(os.environ.get("GM_DATA", "data") + "/because_rows/month_sconj_rows_*.tsv.gz"))
    D = pd.concat([pd.read_csv(f, sep="\t", quoting=csv.QUOTE_MINIMAL, keep_default_na=False, na_values=[""],
        dtype={"sconj": str, "pobj": str, "sentence": str}, engine="python") for f in fs], ignore_index=True)
    D = D[D.sentence.map(keep)].copy()
    for c in ["main_clause_hedon","subor_clause_hedon","pobj_hedon"]: D[c] = pd.to_numeric(D[c], errors="coerce")
    D["has_pobj"] = D.pobj.notna() & (D.pobj.astype(str) != "")
    return D
