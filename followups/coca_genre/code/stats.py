import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
import statsmodels.api as sm
T = pd.read_csv("coca_items_genre.tsv", sep="\t"); B = pd.read_csv("coca_baseline_genre.tsv", sep="\t")
G = {"TV": "TV/MOV", "MOV": "TV/MOV"}
for D in (T, B): D["genre"] = D.genre.replace(G)
ORDER = ["SPOK", "TV/MOV", "FIC", "MAG", "NEWS", "BLOG", "WEB", "ACAD"]
bm = B.groupby("genre").agg_score.agg(["size", "mean", "std"]).reindex(ORDER)
print("BASELINE by genre\n", bm.round(3).to_string())
print("baseline genre effect (one-way ANOVA): F=%.2f p=%.2g" % stats.f_oneway(*[B[B.genre == g].agg_score for g in ORDER]))
rows = []
for item, g in T.groupby("item"):
    tot = len(g)
    # genre-matched baseline: baseline genre means weighted by the item's genre mix
    w = g.genre.value_counts(normalize=True)
    matched = (w * bm["mean"].reindex(w.index)).sum()
    r = dict(item=item, n=tot, mean=g.agg_score.mean(), base_all=B.agg_score.mean(), base_matched=matched)
    r["diff_all"] = r["mean"] - r["base_all"]; r["diff_matched"] = r["mean"] - matched
    for gn in ORDER:
        x = g[g.genre == gn].agg_score; b = B[B.genre == gn].agg_score
        r[f"n_{gn}"] = len(x); r[f"diff_{gn}"] = x.mean() - b.mean() if len(x) >= 30 else np.nan
    # interaction: does the item-vs-baseline gap vary by genre? (genres with >= 30 item lines only)
    ok = [gn for gn in ORDER if (g.genre == gn).sum() >= 30]
    r["genres_ge30"] = len(ok)
    if len(ok) >= 2:
        D = pd.concat([g[g.genre.isin(ok)].assign(x=1), B[B.genre.isin(ok)].assign(x=0)])
        m1 = smf.ols("agg_score ~ x * C(genre)", D).fit(); m0 = smf.ols("agg_score ~ x + C(genre)", D).fit()
        f = sm.stats.anova_lm(m0, m1); r["interaction_F"] = f.F.iloc[1]; r["interaction_p"] = f["Pr(>F)"].iloc[1]
    rows.append(r)
R = pd.DataFrame(rows).sort_values("diff_all")
R.to_csv("coca_genre_by_item.tsv", sep="\t", index=False, float_format="%.4f")
from statsmodels.stats.multitest import multipletests
m = R.interaction_p.notna()
R.loc[m, "interaction_p_holm"] = multipletests(R.loc[m, "interaction_p"], method="holm")[1]
R.to_csv("coca_genre_by_item.tsv", sep="\t", index=False, float_format="%.4f")
key = ["cause", "make", "ensure", "guarantee", "secure", "make sure", "because (clause)", "lead to", "result in", "prevent", "the cause of", "responsible for"]
pd.set_option("display.width", 250)
print(R[R.item.isin(key)][["item", "n", "mean", "diff_all", "diff_matched"] + [f"n_{g}" for g in ORDER]].round(2).to_string(index=False))
print(R[R.item.isin(key)][["item"] + [f"diff_{g}" for g in ORDER] + ["genres_ge30", "interaction_p", "interaction_p_holm"]].round(3).to_string(index=False))
print("items with >=2 genres at >=30 lines:", m.sum(), "| raw p<.05:", (R.interaction_p < .05).sum(), "| Holm p<.05:", (R.interaction_p_holm < .05).sum())
print(R[R.interaction_p < .05][["item", "genres_ge30", "interaction_F", "interaction_p", "interaction_p_holm"]].round(4).to_string(index=False))
print("max |diff_matched - diff_all|: %.3f" % (R.diff_matched - R.diff_all).abs().max())
print(R.assign(sh=R.diff_matched - R.diff_all).sort_values("sh")[["item", "n", "diff_all", "diff_matched", "sh"]].round(3).iloc[[0,1,2,-3,-2,-1]].to_string(index=False))
