"""Glass's because method (whole AskReddit month, her rows) applied to the connectives of our 101 that spaCy tags SCONJ, minus since/as/for/so
(left out: separating their senses is too controversial).
Effect clause: main clause for because / because of; subordinate clause for why (it names the explained fact). Reference = her because figure: the main clause of ALL 'because'
rows (her paper's measure). Welch t-test, Cohen's d (pooled SD), Holm over the items tested against each reference."""
import numpy as np, pandas as pd
from scipy import stats as st
D = pd.read_pickle("sconj.pkl")
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj
def cmp(a, b):
    a, b = a.dropna(), b.dropna(); t, p = st.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var()) / (len(a)+len(b)-2))
    return dict(n=len(a), mean=a.mean(), sd=a.std(), pct_below5=100*(a<5).mean(), ref_n=len(b), ref_mean=b.mean(),
                diff=a.mean()-b.mean(), d=(a.mean()-b.mean())/sp, t=t, p=p)
bec = D[D.sconj == "because"]; bec_cl = bec[~bec.has_pobj]; bec_of = bec[bec.has_pobj]
REF = bec.main_clause_hedon
items = [("because of", bec_of, "main_clause_hedon", "main clause"), ("because (clause)", bec_cl, "main_clause_hedon", "main clause")]
items += [(w, D[D.sconj == w], "subor_clause_hedon", "subordinate clause") for w in ["why"]]
rows = []
for name, X, col, lab in items:
    other = "subor_clause_hedon" if col == "main_clause_hedon" else "main_clause_hedon"
    r = dict(item=name, rows=len(X), effect_clause=lab); r.update(cmp(X[col], REF))
    B = D[(D.sconj != "because") & (D.sconj != name)]          # her baseline: all other conjunctions (minus the item)
    rb = cmp(X[col], B[col]); r.update(base_mean=rb["ref_mean"], diff_base=rb["diff"], d_base=rb["d"], p_base=rb["p"])
    r["other_clause_mean"] = X[other].mean(); rows.append(r)
R = pd.DataFrame(rows)
tested = R.item.isin(["because of", "why"])      # because (clause) = the rest of the reference: shown, not tested
R["p_holm"] = np.nan; R.loc[tested, "p_holm"] = holm(R.loc[tested, "p"])
R["p_base_holm"] = holm(R.p_base)
R.loc[len(R)] = dict(item="REFERENCE: because, all (her measure)", rows=len(bec), effect_clause="main clause", n=REF.notna().sum(),
                     mean=REF.mean(), sd=REF.std(), pct_below5=100*(REF.dropna()<5).mean())
R.to_csv("results/because_method_vs_because.tsv", sep="\t", index=False, float_format="%.6g")
pd.set_option("display.width", 250)
print(R[["item","rows","effect_clause","n","mean","pct_below5","diff","d","p","p_holm","base_mean","diff_base","d_base","p_base_holm","other_clause_mean"]].round(3).to_string(index=False))
