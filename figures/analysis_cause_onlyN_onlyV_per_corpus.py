"""Per-corpus version of analysis_cause_onlyN_onlyV.py (11 Nov 2026, Dean): cause vs each of the 19 expressions WITHIN each corpus,
only N and only V (raw), cluster bootstrap over effect words (10,000), Holm within corpus x measure (19 tests) and across all corpora per measure.
Cells with < 30 lines not tested. Output: analysis_cause_onlyN_onlyV_per_corpus_pairwise.tsv (+ printed summary, saved as .txt)."""
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
ITEMS = ["cause","because (clause)","force","compel","make","oblige","sufficient for","enough for","produce","ensure","guarantee",
         "contribute to","permit","let","allow","influence","enable","encourage","necessary for","make a difference to"]
OTH = ITEMS[1:]; C = ["ententen21","bnc","reddit","coca"]; B = 10000; rng = np.random.default_rng(20261111)
L = pd.read_pickle("/root/work/data/results/lines_raw.pkl"); L = L[L.item.isin(ITEMS)]
rows = []
for M in "NV":
    for c in C:
        X = L[(L.corpus == c) & L[f"score_{M}"].notna()]
        A = X.groupby([f"{M}_keys", "item"])[f"score_{M}"].agg(["sum", "size"]).unstack(fill_value=0)
        S = A["sum"].reindex(columns=ITEMS, fill_value=0).values; N = A["size"].reindex(columns=ITEMS, fill_value=0).values
        n = N.sum(0); nk = len(S); bm = []
        for s in range(0, B, 500):
            W = rng.multinomial(nk, np.full(nk, 1 / nk), size=500).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"): bm.append((W @ S) / (W @ N))
        bm = np.vstack(bm); obs = S.sum(0) / N.sum(0)
        for j, it in enumerate(ITEMS[1:], 1):
            if n[j] < 30: rows.append(dict(measure=M, corpus=c, other=it, n_other=int(n[j]), tested=False)); continue
            d = bm[:, 0] - bm[:, j]; d = d[~np.isnan(d)]
            p = max(min(1, 2 * min((d >= 0).mean(), (d <= 0).mean())), 1 / len(d))
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(measure=M, corpus=c, other=it, n_cause=int(n[0]), n_other=int(n[j]), diff=obs[0] - obs[j], ci_lo=lo, ci_hi=hi, p_boot=p, tested=True))
R = pd.DataFrame(rows); T = R[R.tested].copy()
T["holm_in_corpus"] = T.groupby(["measure", "corpus"]).p_boot.transform(lambda v: multipletests(v, method="holm")[1])
T["holm_all"] = T.groupby("measure").p_boot.transform(lambda v: multipletests(v, method="holm")[1])
T.to_csv("/root/work/data/figures/analysis_cause_onlyN_onlyV_per_corpus_pairwise.tsv", sep="\t", index=False, float_format="%.5g")
for M in "NV":
    for c in C:
        t = T[(T.measure == M) & (T.corpus == c)]; u = R[(R.measure == M) & (R.corpus == c) & ~R.tested]
        print(f"{M} {c:11s} n_cause={int(t.n_cause.iloc[0]):5d} tested {len(t)}: cause lower in {(t['diff']<0).sum()}, CI below 0 in {(t.ci_hi<0).sum()}, "
              f"Holm(in corpus)<.05 in {(t.holm_in_corpus<.05).sum()}, at floor in {(t.p_boot<=1e-4).sum()}; max holm {t.holm_in_corpus.max():.3g}"
              + (f"; not tested (<30): {', '.join(u.other)}" if len(u) else ""))
        w = t[t.p_boot > 1e-4]
        if len(w): print(w[["other", "n_other", "diff", "ci_lo", "ci_hi", "p_boot", "holm_in_corpus", "holm_all"]].round(4).to_string(index=False))
