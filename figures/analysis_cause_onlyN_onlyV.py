"""Is cause more negative than the other 19 expressions when only the effect NOUN or only the effect VERB is scored?
(11 Nov 2026, Dean). Companion to fig_violins_sufficiency_groups_N_V_combined.py: same 20 expressions, same lines
(raw scoring, measure N = score_N, measure V = score_V), every corpus included however few lines it has (11 Nov 2026,
Dean; first version left out cells with < 30 lines), each corpus weighted equally, so every mean is the black bar in the figure.
Bootstrap resamples in which a small cell happens to draw no lines are dropped (counted in the output).

Design follows analysis_sufficiency_groups.py (section 6): the unit of inference for "cause vs the others" is the
EXPRESSION, because lines share effect words and are not independent.
  1. Item level: cause vs the 19 other expressions (and vs the 18 without because): Crawford & Howell (1998) single-case
     t-test, the estimated share of such expressions scoring below cause (Crawford & Garthwaite 2002), cause's rank,
     the gap to the next lowest expression, a robust z (median / MAD).
  2. Per corpus: the same within each corpus (expressions with n >= 30 in that corpus).
  3. Pairwise, cause vs each of the 19: difference of the corpus-weighted means (over the corpora where both have
     n >= 30); 95% CI and two-sided p by a cluster bootstrap that resamples effect words (N_keys / V_keys) within each
     corpus (a word shared by two expressions is resampled together), Holm over the 19; per-corpus Welch t-tests on
     the lines (naive: lines treated as independent), Holm over all cause-vs-X-in-corpus tests; line-level Cohen's d
     and the probability that a random effect of X scores higher than a random effect of cause.
Input: data/results/lines_raw.pkl. Output: data/figures/analysis_cause_onlyN_onlyV.txt and _pairwise.tsv
Usage: python figures/analysis_cause_onlyN_onlyV.py [all]   (all -> ..._allcorpora.txt/.tsv)
"""
import io
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from causesent import config

GROUPS = {"cause/because": ["cause", "because (clause)"],
          "sufficiency": ["force", "compel", "make", "oblige", "sufficient for", "enough for", "produce", "ensure", "guarantee"],
          "not sufficiency": ["contribute to", "permit", "let", "allow", "influence", "enable", "encourage", "necessary for", "make a difference to"]}
ITEMS = [i for g in GROUPS.values() for i in g]; OTHERS = [i for i in ITEMS if i != "cause"]; EIGHTEEN = OTHERS[1:]
CORPORA = ["ententen21", "bnc", "reddit", "coca"]; B = 10000
import sys, itertools
ALL = len(sys.argv) > 1 and sys.argv[1] == "all"   # "all": no corpus left out however few lines (11 Nov 2026, Dean); default: < 30 left out
MIN_N = 1 if ALL else 30
rng = np.random.default_rng(20261111)
config.ensure_dirs(); OUT = config.FIGURES / ("analysis_cause_onlyN_onlyV" + ("_allcorpora" if ALL else ""))
log = io.StringIO(); say = lambda *a: print(*a, file=log)
show = lambda i: "because" if i == "because (clause)" else i


def crawford_howell(x, s):
    n = len(s); t = (x - s.mean()) / (s.std(ddof=1) * np.sqrt((n + 1) / n)); df = n - 1
    return t, df, 2 * stats.t.sf(abs(t), df), stats.t.cdf(t, df)


Lall = pd.read_pickle(config.RESULTS / "lines_raw.pkl"); Lall = Lall[Lall.item.isin(ITEMS)]
rows = []
for M, name in [("N", "ONLY NOUNS SCORED (measure N)"), ("V", "ONLY VERBS SCORED (measure V)")]:
    X = Lall.loc[Lall[f"score_{M}"].notna(), ["corpus", "item", f"score_{M}", f"{M}_keys"]].rename(columns={f"score_{M}": "y", f"{M}_keys": "key"})
    n = X.groupby(["item", "corpus"]).size().unstack().reindex(index=ITEMS, columns=CORPORA).fillna(0).astype(int)
    ok = n >= MIN_N
    X = X[[ok.loc[i, c] for i, c in zip(X.item, X.corpus)]]
    cm = X.groupby(["item", "corpus"]).y.mean().unstack().reindex(index=ITEMS, columns=CORPORA)   # NaN where n < 30
    m = cm.mean(axis=1)                                                                            # = black bar in the figure
    say("=" * 110); say(f"{name}: raw Hedonometer scores, each corpus weighted equally, " + ("every corpus included however few lines" if ALL else f"corpora with < {MIN_N} lines left out") + ""); say("=" * 110)
    say(f"lines: {len(X):,}; per-expression means (lowest first; smallest corpus in brackets if under 30 lines):")
    for i in m.sort_values().index: say(f"   {show(i):22s} {m[i]:.3f}" + (f"   (smallest corpus: {n.loc[i].idxmin()} {n.loc[i].min()} lines)" if n.loc[i].min() < 30 else ""))

    # 1. item level
    xc = m["cause"]
    say("\n1. ITEM LEVEL (unit = expression)")
    for lab, its in [("the other 19", OTHERS), ("the 18 without because", EIGHTEEN)]:
        s = m[its].values; t, df, p, share = crawford_howell(xc, s)
        med, mad = np.median(s), stats.median_abs_deviation(s, scale="normal")
        say(f"   cause {xc:.3f} vs {lab}: mean {s.mean():.3f} (SD {s.std(ddof=1):.3f}, range {s.min():.3f}-{s.max():.3f}); difference {xc - s.mean():+.3f} "
            f"= {(xc - s.mean()) / s.std(ddof=1):.1f} SDs; Crawford-Howell t({df}) = {t:.2f}, two-sided p = {p:.1e}, one-sided p = {share:.1e}; "
            f"robust z = {(xc - med) / mad:.1f}")
    o = m[OTHERS]
    say(f"   rank of cause: {int(m.rank()['cause'])} of {len(m)}; next lowest = {show(o.idxmin())} {o.min():.3f} (gap {xc - o.min():+.3f}); "
        f"second lowest gap among the others: {np.sort(o.values)[1] - o.min():+.3f}")
    say(f"   (a pure rank test cannot do better than p = 1/20 = .05 one-sided with 20 expressions; the Crawford-Howell test uses the size of the gap)")
    for gname, its in GROUPS.items():
        if gname == "cause/because": continue
        s = m[its].values; t, df, p, _ = crawford_howell(xc, s)
        say(f"   cause vs the {gname} group ({len(its)}): mean {s.mean():.3f}; Crawford-Howell t({df}) = {t:.2f}, p = {p:.1e}")

    # sufficiency-entailing vs not (item level, as in analysis_sufficiency_groups.py): Welch's t and the exact permutation test
    # over all C(18, 9) = 48,620 splits of the 18 expressions into two groups of 9
    suf, nos = m[GROUPS["sufficiency"]].values, m[GROUPS["not sufficiency"]].values; v18 = np.concatenate([suf, nos]); obs = suf.mean() - nos.mean()
    null = np.array([v18[list(c)].mean() - np.delete(v18, list(c)).mean() for c in itertools.combinations(range(18), 9)])
    w = stats.ttest_ind(suf, nos, equal_var=False)
    say(f"   sufficiency-entailing vs not: {suf.mean():.3f} vs {nos.mean():.3f}, difference {obs:+.3f}; Welch t({w.df:.1f}) = {w.statistic:.2f}, p = {w.pvalue:.3f}; "
        f"exact permutation p = {np.mean(np.abs(null) >= abs(obs) - 1e-12):.3f}")

    # 2. per corpus
    say("\n2. PER CORPUS (every expression with any lines in that corpus)")
    for c in CORPORA:
        col = cm[c].dropna(); s = col.drop("cause"); t, df, p, _ = crawford_howell(col["cause"], s.values)
        say(f"   {c:11s} cause {col['cause']:.3f}; others mean {s.mean():.3f} (n = {len(s)}); next lowest {show(s.idxmin())} {s.min():.3f} "
            f"(gap {col['cause'] - s.min():+.3f}); rank {int(col.rank()['cause'])}/{len(col)}; Crawford-Howell t({df}) = {t:.2f}, p = {p:.1e}")

    # 3. pairwise: cluster bootstrap over effect words within corpus
    boot = np.full((B, len(CORPORA), len(ITEMS)), np.nan)
    for k, c in enumerate(CORPORA):
        A = X[X.corpus == c].groupby(["key", "item"]).y.agg(["sum", "size"]).unstack(fill_value=0)
        S = A["sum"].reindex(columns=ITEMS, fill_value=0).values; Nn = A["size"].reindex(columns=ITEMS, fill_value=0).values
        nk = len(S); pv = np.full(nk, 1 / nk)
        for start in range(0, B, 500):
            W = rng.multinomial(nk, pv, size=min(500, B - start)).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"): boot[start:start + len(W), k] = (W @ S) / (W @ Nn)
    boot[:, ~ok.loc[ITEMS].values.T] = np.nan
    ic = ITEMS.index("cause"); R = []
    for j in OTHERS:
        jj = ITEMS.index(j); cs = [c for c in CORPORA if ok.loc[j, c]]; ks = [CORPORA.index(c) for c in cs]
        diff = cm.loc["cause", cs].mean() - cm.loc[j, cs].mean()
        bd = boot[:, ks, ic].mean(1) - boot[:, ks, jj].mean(1); n_drop = int(np.isnan(bd).sum()); bd = bd[~np.isnan(bd)]
        lo, hi = np.percentile(bd, [2.5, 97.5]); pb = min(1.0, 2 * min((bd >= 0).mean(), (bd <= 0).mean()))
        welch = []; dd = []; ps = []
        for c in cs:
            a = X[(X.corpus == c) & (X.item == "cause")].y.values; b = X[(X.corpus == c) & (X.item == j)].y.values
            welch.append(stats.ttest_ind(a, b, equal_var=False).pvalue)
            dd.append((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
            ps.append(stats.mannwhitneyu(b, a).statistic / (len(a) * len(b)))
        R.append(dict(measure=M, other=show(j), corpora=len(cs), cause=cm.loc["cause", cs].mean(), other_mean=cm.loc[j, cs].mean(), diff=diff,
                      ci_lo=lo, ci_hi=hi, p_boot=max(pb, 1 / len(bd)), p_boot_floor=(pb == 0), corpora_cause_lower=int((cm.loc["cause", cs] < cm.loc[j, cs]).sum()),
                      welch_p_list=welch, cohens_d=np.mean(dd), P_other_higher=np.mean(ps), smallest_cell=int(n.loc[j, cs].min()), boot_dropped=n_drop))
    R = pd.DataFrame(R); R["p_boot_holm"] = multipletests(R.p_boot, method="holm")[1]
    allw = np.concatenate(R.welch_p_list.values); hw = multipletests(allw, method="holm")[1]
    say(f"\n3. PAIRWISE: cause minus each other expression (CI and p: cluster bootstrap over effect words within corpus, {B:,} resamples; Holm over 19)")
    say(f"   naive per-corpus Welch t-tests on the lines: {int((hw < 0.05).sum())} of {len(hw)} cause-vs-X-in-corpus tests significant after Holm "
        f"(largest Holm p = {hw.max():.2g})")
    R["welch_max_p_holm"] = [hw[sum(R.corpora[:k]):sum(R.corpora[:k + 1])].max() for k in range(len(R))]
    tab = R[["other", "corpora", "cause", "other_mean", "diff", "ci_lo", "ci_hi", "p_boot", "p_boot_holm", "corpora_cause_lower", "welch_max_p_holm", "cohens_d", "P_other_higher", "smallest_cell", "boot_dropped"]]
    say(tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    say(f"   p_boot = {1 / B:.0e} means no resample out of {B:,} reversed the sign (p < {1 / B:.0e}).")
    say(f"   bootstrap CI excludes 0 in {int(((R.ci_hi < 0) | (R.ci_lo > 0)).sum())}/19 pairs; cause lower in every corpus in "
        f"{int((R.corpora_cause_lower == R.corpora).sum())}/19 pairs; Cohen's d range {R.cohens_d.min():.2f} to {R.cohens_d.max():.2f}; "
        f"P(other higher) range {R.P_other_higher.min():.3f}-{R.P_other_higher.max():.3f}\n")
    rows.append(R.drop(columns=["welch_p_list"]))

pd.concat(rows).to_csv(str(OUT) + "_pairwise.tsv", sep="\t", index=False, float_format="%.5g")
open(str(OUT) + ".txt", "w").write(log.getvalue()); print(log.getvalue())
