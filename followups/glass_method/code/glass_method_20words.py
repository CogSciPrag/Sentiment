"""Follow-up study (7 Dec 2026): Glass's (2023) OWN cause method applied to the 20 expressions of the
paper's main comparison (cause, because; 9 clearly sufficiency-entailing; 9 clearly not).

Data = the 5 Nov 2026 run (code/verb_month.py): her code unchanged on the whole AskReddit month (Jan 2018), clean spaCy
3.6.0, labMT-en-v2. Nothing is re-parsed: rows come from data/verb_rows (the output of code/verb_month.py) and
multiword_rows.tsv.gz. Her filters as on 5 Nov: ASCII-only clauses; verb >= 2 per million (flags taken from
cause_method_vs_cause.tsv). NO minimum count (Glass has none).
Measure = her direct-object score (the object's lemma, one Hedonometer word, no 4-6 band).
Which of the 20 can be scored (classification_101.tsv):
  her code unchanged: force make produce ensure guarantee | allow enable encourage influence let permit
  not scorable: contribute to (her code scores what is contributed, not what it is contributed to),
    make a difference to (pooled with make; the object is always 'difference', score 4.78); sufficient for, enough for, necessary for (copular be is AUX: no verb for her code); compel, oblige (< 2 pmw: her frequency filter)
  because: her because method (main clause, 4-6 band) is a different measure; reported from because_method_vs_because.tsv.
Analyses (item = unit of inference, as in analysis_sufficiency_groups.py):
  A: her code unchanged, 5 vs 6.   B: A without encourage (object = causee).   C: A without make. (No adaptation.)
  Each with pronouns kept (her method) and without (main study's no-pronoun rule).
  group tests as in the main paper (Welch over expressions), exact permutation (two-sided, and one-sided in the direction Glass's account predicts: sufficiency < not),
  Hedges' g, JZS BF01, line-level mixed model (1 | expression). cause vs each expression and vs her baseline: Student's t as in her code (rp.ttest default), Holm, d and
  Crawford-Howell cause vs the scorable 18-subset.
Usage: python code/glass_method_20words.py   (run from followups/glass_method/; inputs: see README)
"""
import glob, csv, io, itertools
import numpy as np, pandas as pd
from scipy import stats, integrate
import statsmodels.formula.api as smf
import contextlib

import os
DATA = os.environ.get("GM_DATA", "data") + "/"   # inputs that contain corpus text (not in the repository; see README)
GM = "results/"                                     # text-free tables of the 5 Nov 2026 run (in the repository)
SUF = ["force", "compel", "make", "oblige", "sufficient for", "enough for", "produce", "ensure", "guarantee"]
NOT = ["contribute to", "permit", "let", "allow", "influence", "enable", "encourage", "necessary for", "make a difference to"]
SINGLE = ["cause", "force", "make", "produce", "ensure", "guarantee", "compel", "oblige", "allow", "enable", "encourage", "influence", "let", "permit"]
ADAPT = ["contribute to", "make a difference to"]
REASON = {"contribute to": "effect is the object of 'to', not the direct object",
          "make a difference to": "pooled with make; the object is always 'difference'",
          "sufficient for": "copular 'be' is tagged AUX, not VERB, so her code finds no verb; effect is the object of 'for'",
          "enough for": "copular 'be' is tagged AUX, not VERB, so her code finds no verb; effect is the object of 'for'",
          "necessary for": "copular 'be' is tagged AUX, not VERB, so her code finds no verb; effect is the object of 'for'",
          "compel": "below her frequency filter (0.82 per million < 2)", "oblige": "below her frequency filter (0.41 per million < 2)"}
PR = {"i","me","my","mine","myself","you","your","yours","yourself","yourselves","ya","u","he","him","his","himself","she","her","hers","herself","it","its","itself","we","us","our","ours","ourselves","they","them","their","theirs","themselves","em","'em","one","oneself","this","that","these","those","which","who","whom","whose","what","whoever","whomever","whatever","whichever","everyone","everybody","someone","somebody","anyone","anybody","no one","nobody","nothing","everything","something","anything","none"}
EX = set("’‘“”´—-–―é:.…\t\n")
ascii_ok = lambda s: all(ord(c) < 128 for c in str(s) if c not in EX)
VF = ["verb","trans_intrans","clause","subreddit","clause_hedon","dobj","dobj_ont","nsubj","nsubj_ont","ccomp","ccomp_hedon","nsubj_hedon","dobj_hedon"]
rng = np.random.default_rng(20261207)
log = io.StringIO(); say = lambda *a: (print(*a), print(*a, file=log))

# ---------------------------------------------------------------- rows
files = sorted(glob.glob(DATA + "verb_rows/out_*/chunk_*.tsv"))
D = pd.concat([pd.read_csv(f, sep="\t", names=VF, header=None, quoting=csv.QUOTE_MINIMAL, keep_default_na=False, na_values=[""],
               dtype=str, engine="python") for f in files], ignore_index=True)
D = D[D.verb.isin(SINGLE)]; D = D[D.clause.map(ascii_ok)].copy()
D["score"] = pd.to_numeric(D.dobj_hedon, errors="coerce"); D["effect"] = D.dobj.astype(str); D["item"] = D.verb
M = pd.read_csv(DATA + "multiword_rows.tsv.gz", sep="\t", keep_default_na=False, na_values=[""], dtype={"effect": str, "clause": str})
M = M[M.item.isin(ADAPT) & M.clause.map(ascii_ok)].copy(); M["score"] = pd.to_numeric(M.score, errors="coerce")
ROWS = pd.concat([D[["item", "effect", "score", "clause"]], M[["item", "effect", "score", "clause"]]], ignore_index=True)
ROWS["is_pron"] = ROWS.effect.str.lower().isin(PR)
REF = pd.read_csv(GM + "cause_method_vs_cause.tsv", sep="\t"); FREQ = dict(zip(REF.verb, REF.passes_freq_filter))
B10 = pd.read_csv(DATA + "val10M_verb_clause_df.csv.gz", index_col=0, low_memory=False)
B10 = B10[B10.verb != "cause"]; BASE = {"pron": B10.dobj_hedon.dropna(),
       "nopron": B10.loc[~B10.dobj.astype(str).str.lower().isin(PR), "dobj_hedon"].dropna()}
because = pd.read_csv(GM + "because_method_vs_because.tsv", sep="\t").set_index("item")

def scores(it, var):
    x = ROWS[ROWS.item == it]
    if var == "nopron": x = x[~x.is_pron]
    return x.score.dropna()
def ok(it, var): return it not in REASON and (FREQ.get(it, True) in (True, "True")) and len(scores(it, var)) >= 2   # no minimum count: Glass has none; >= 2 only so an SD exists
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj
def welch(a, b):   # Student's t (equal variances), as in Glass's code (researchpy rp.ttest default)
    t = stats.ttest_ind(a, b, equal_var=True); sp = np.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var()) / (len(a)+len(b)-2))
    return a.mean() - b.mean(), (a.mean() - b.mean()) / sp, t.pvalue
def hedges_g(a, b):
    n1, n2 = len(a), len(b); sp = np.sqrt(((n1-1)*a.var(ddof=1) + (n2-1)*b.var(ddof=1)) / (n1+n2-2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4*(n1+n2) - 9))
def jzs_bf10(t, n1, n2, r=0.707):
    N = n1*n2/(n1+n2); nu = n1+n2-2
    f = lambda g: (1+N*g*r**2)**-0.5 * (1+t**2/((1+N*g*r**2)*nu))**(-(nu+1)/2) * (2*np.pi)**-0.5 * g**-1.5 * np.exp(-1/(2*g))
    return integrate.quad(f, 0, np.inf)[0] / (1+t**2/nu)**(-(nu+1)/2)
def crawford_howell(x, s):
    n = len(s); t = (x - s.mean()) / (s.std(ddof=1) * np.sqrt((n+1)/n)); return t, n-1, 2*stats.t.sf(abs(t), n-1)

# ---------------------------------------------------------------- per-expression table
T = []
for var in ("pron", "nopron"):
    ca = scores("cause", var)
    for it in ["cause"] + SUF + NOT:
        g = "cause" if it == "cause" else ("sufficiency-entailing" if it in SUF else "not sufficiency-entailing")
        meth = "not scorable" if it in REASON else "her code unchanged"
        x = scores(it, var) if it not in REASON or it in ("compel", "oblige") else pd.Series(dtype=float)
        r = dict(variant=var, group=g, item=it, method=meth, reason=REASON.get(it, ""), n=len(x), scorable=(it == "cause") or ok(it, var),
                 pct_pronoun=100 * ROWS[(ROWS.item == it)].dropna(subset=["score"]).is_pron.mean() if len(x) else np.nan)
        if r["scorable"]:
            r.update(mean=x.mean(), sd=x.std(), median=x.median(), pct_below5=100 * (x < 5).mean())
            d, dd, p = welch(x, BASE[var]); r.update(vs_baseline_diff=d, vs_baseline_d=dd, vs_baseline_p=p)
            if it != "cause": d, dd, p = welch(x, ca); r.update(vs_cause_diff=d, vs_cause_d=dd, vs_cause_p=p)
        T.append(r)
T = pd.DataFrame(T)
for var in ("pron", "nopron"):
    m = (T.variant == var) & T.scorable & (T.item != "cause")
    T.loc[m, "vs_cause_p_holm"] = holm(T.loc[m, "vs_cause_p"]); m2 = (T.variant == var) & T.scorable
    T.loc[m2, "vs_baseline_p_holm"] = holm(T.loc[m2, "vs_baseline_p"])
T.to_csv("results/glass_method_20words_items.tsv", sep="\t", index=False, float_format="%.5g")
say("=" * 110); say("GLASS'S OWN CAUSE METHOD ON THE 20 EXPRESSIONS (AskReddit, Jan 2018, whole month; direct object, one Hedonometer word)"); say("=" * 110)
for var, name in (("pron", "pronoun objects kept (her method)"), ("nopron", "pronoun objects not scored (main study's rule)")):
    say(f"\n-- {name}; baseline = all other verbs, her 10M words: {BASE[var].mean():.3f} (n {len(BASE[var]):,})")
    say(T[T.variant == var][["group", "item", "method", "n", "pct_pronoun", "mean", "pct_below5", "vs_cause_diff", "vs_cause_d", "vs_cause_p_holm",
        "vs_baseline_diff", "vs_baseline_p_holm", "reason"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- group tests
def group_test(suf, not_, label, var):
    mean = T[T.variant == var].set_index("item")["mean"]; a, b = mean[suf].values, mean[not_].values; v = np.r_[a, b]
    obs = a.mean() - b.mean(); n1, n2 = len(a), len(b)
    diffs = np.array([v[list(c)].mean() - np.delete(v, list(c)).mean() for c in itertools.combinations(range(n1+n2), n1)])
    w = stats.ttest_ind(a, b, equal_var=False); se = np.sqrt(a.var(ddof=1)/n1 + b.var(ddof=1)/n2)
    ci = obs + np.array([-1, 1]) * stats.t.ppf(0.975, w.df) * se
    L = ROWS[ROWS.item.isin(suf + not_)].dropna(subset=["score"])
    if var == "nopron": L = L[~L.is_pron]
    L = L.assign(grp=pd.Categorical(np.where(L.item.isin(suf), "suf", "not"), ["not", "suf"]))
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        mm = smf.mixedlm("score ~ grp", L, groups="item").fit(reml=True)
    return dict(analysis=label, variant=var, n_suf=n1, n_not=n2, suf=a.mean(), not_=b.mean(), diff=obs, ci95_lo=ci[0], ci95_hi=ci[1],
                welch_t=w.statistic, welch_df=w.df, welch_p=w.pvalue, perm_p_two=np.mean(np.abs(diffs) >= abs(obs) - 1e-12),
                perm_p_glass_direction=np.mean(diffs <= obs + 1e-12), n_relabellings=len(diffs), hedges_g=hedges_g(a, b),
                bf01=1 / jzs_bf10(w.statistic, n1, n2), mixed_b=mm.params["grp[T.suf]"], mixed_se=mm.bse["grp[T.suf]"], mixed_p=mm.pvalues["grp[T.suf]"], lines=len(L))
G = []
for var in ("pron", "nopron"):
    sc = lambda its: [i for i in its if ok(i, var)]
    single_not = [i for i in NOT if i not in ADAPT]
    G.append(group_test(sc(SUF), sc(single_not), "A. her code unchanged (single-word verbs)", var))
    G.append(group_test(sc(SUF), [i for i in sc(single_not) if i != "encourage"], "B. A without encourage (object = causee)", var))
    G.append(group_test([i for i in sc(SUF) if i != "make"], sc(single_not), "C. A without make (objects mostly non-causal: make sense/money)", var))
G = pd.DataFrame(G); G.to_csv("results/glass_method_20words_groups.tsv", sep="\t", index=False, float_format="%.5g")
say("\n" + "=" * 110); say("SUFFICIENCY-ENTAILING vs NOT (item level; Glass's account predicts sufficiency < not)"); say("=" * 110)
say(G[["analysis", "variant", "n_suf", "n_not", "suf", "not_", "diff", "ci95_lo", "ci95_hi", "welch_p", "perm_p_two", "perm_p_glass_direction",
       "hedges_g", "bf01", "mixed_b", "mixed_p", "lines"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- cause vs the scorable 18-subset
say("\n" + "=" * 110); say("CAUSE vs THE SCORABLE EXPRESSIONS (Crawford-Howell, item level)"); say("=" * 110)
for var in ("pron", "nopron"):
    t_ = T[(T.variant == var) & T.scorable].set_index("item"); s = t_.loc[t_.index != "cause", "mean"]
    t, df, p = crawford_howell(t_.loc["cause", "mean"], s.values)
    say(f"  {var}: cause {t_.loc['cause','mean']:.3f} (n {int(t_.loc['cause','n']):,}) vs {len(s)} expressions, mean {s.mean():.3f}, lowest {s.idxmin()} {s.min():.3f}; "
        f"t({df}) = {t:.2f}, p = {p:.1e}; every pairwise Student t vs cause Holm p <= {t_.vs_cause_p_holm.max():.1e}; smallest d = {t_.vs_cause_d.min():.2f} ({t_.vs_cause_d.idxmin()})")
bt = pd.read_csv("../because_glass_method/results/because_tests.tsv", sep="\t")
b = bt[(bt.target == "because (all, as in her paper)") & (bt.measure == "main clause (effect)") & (bt.baseline == "all other conjunctions (her baseline)")].iloc[0]
say(f"\n  because, her because method exactly (all because rows, main clause, 4-6 band; whole month; because_glass_method/because_tests.tsv): "
    f"{b.mean_a:.3f} (n {int(b.n_a):,}) vs all other conjunctions {b.mean_b:.3f} (n {int(b.n_b):,}); diff {b['diff']:+.3f}, Student t = {b.t_student:.1f}, d = {b.cohens_d:.2f}")
open("results/glass_method_20words_report.txt", "w").write(log.getvalue())
