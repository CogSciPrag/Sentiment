"""Her comparisons (notebook cells 144-167) on the whole month, plus the split into because (clause) and because of.
- non-ASCII filter on the sentence (her drop_or_keep_non_ascii, cell 100)
- 'because' vs all other subordinating conjunctions: means, her t-test (researchpy rp.ttest default = Student's t,
  equal variances), Welch's t-test as a check, Cohen's d, and % below 5 (her get_percent_below_5_sconj).
- because (clause) = rows with sconj 'because' and no prepositional object; because of = sconj 'because' with a pobj."""
import glob, sys, json, csv
import numpy as np, pandas as pd
from scipy import stats as st
CF = ["sentence", "subreddit", "sconj", "main_clause", "subor_clause", "pobj", "pobj_ont", "pobj_hedon", "main_clause_hedon", "subor_clause_hedon"]
files = sorted(glob.glob(sys.argv[1] + "/chunk_*.tsv"))
D = pd.concat([pd.read_csv(f, sep="\t", names=CF, header=None, quoting=csv.QUOTE_MINIMAL, keep_default_na=False, na_values=[""],
                           dtype={"sconj": str, "pobj": str, "sentence": str}, engine="python") for f in files], ignore_index=True)
n_raw = len(D)
EXC = ["’", "‘", "“", "”", "´", "—", "-", "–", "–", "–", "―", "é", ":", ".", "…", "\t", "\n"]
def keep(s):
    s = "".join(c for c in str(s) if c not in EXC); return all(ord(c) < 128 for c in s)
D = D[D.sentence.map(keep)].copy()
for c in ["main_clause_hedon", "subor_clause_hedon", "pobj_hedon"]: D[c] = pd.to_numeric(D[c], errors="coerce")
D["is_because"] = D.sconj == "because"
D["has_pobj"] = D.pobj.notna() & (D.pobj.astype(str) != "")
COLLOQ = {"cause", "'cause", "cuz", "cos", "coz", "bc", "b/c", "becuase", "becasue", "cus"}
def compare(a, b):
    a, b = a.dropna(), b.dropna()
    t, p = st.ttest_ind(a, b, equal_var=True); tw, pw = st.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return dict(n_a=len(a), mean_a=a.mean(), sd_a=a.std(), n_b=len(b), mean_b=b.mean(), sd_b=b.std(), diff=a.mean() - b.mean(),
                t_student=t, p_student=p, p_welch=pw, cohens_d=(a.mean() - b.mean()) / sp,
                pct_below5_a=100 * (a < 5).mean(), pct_below5_b=100 * (b < 5).mean())
others = D[~D.is_because]; others_nc = D[~D.is_because & ~D.sconj.isin(COLLOQ)]
rows = []
for target, A in [("because (all, as in her paper)", D[D.is_because]), ("because (clause)", D[D.is_because & ~D.has_pobj]), ("because of", D[D.is_because & D.has_pobj])]:
    for col, lab in [("main_clause_hedon", "main clause (effect)"), ("subor_clause_hedon", "subordinate clause / PP (cause)"), ("pobj_hedon", "object of 'because of' (cause)")]:
        if col == "pobj_hedon" and target == "because (clause)": continue
        for bl, B in [("all other conjunctions (her baseline)", others), ("other conjunctions, colloquial 'cause/cuz/cos removed", others_nc)]:
            r = compare(A[col], B[col]); r.update(target=target, measure=lab, baseline=bl); rows.append(r)
R = pd.DataFrame(rows)[["target", "measure", "baseline", "n_a", "mean_a", "sd_a", "n_b", "mean_b", "sd_b", "diff", "t_student", "p_student", "p_welch", "cohens_d", "pct_below5_a", "pct_below5_b"]]
info = dict(chunks=len(files), rows_before_ascii_filter=n_raw, rows=len(D), because=int(D.is_because.sum()),
            because_of=int((D.is_because & D.has_pobj).sum()), colloquial=int(D.sconj.isin(COLLOQ).sum()))
if len(sys.argv) > 2:
    R.to_csv(sys.argv[2] + "/because_tests.tsv", sep="\t", index=False, float_format="%.6g")
    D.sconj.value_counts().rename_axis("sconj").reset_index(name="n").to_csv(sys.argv[2] + "/sconj_counts.tsv", sep="\t", index=False)
    json.dump(info, open(sys.argv[2] + "/info.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
print(info); print(R.round(4).to_string(index=False))
