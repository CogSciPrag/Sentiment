"""Glass's cause method on the whole AskReddit month (January 2018) for the single-word verbs of our 101, tested against
her 'cause' figure. Her filters, as in her post-processing (cells 69-86) and our earlier month summary: verb frequency
>= 2 per million words (her pmw: WordNet-lemmatised word counts of the whole month), ASCII-only clauses.
Main measure = her direct-object score (the object's lemma, one Hedonometer word, no 4-6 band). Secondary = her
clausal-complement score (ccomp; mean of the words outside 4-6). Minimum 30 scored rows for a mean.
Reference A = 'cause' on the same month and code (same data as the other verbs). Reference B = 'cause' in Glass's own
posted output (glass_osf/verb_clause_df.csv, her first 10M words: the figure in her paper).
Tests: Welch t, Cohen's d (pooled SD), Holm over the verbs tested against each reference.
Variant NOPRON=1: pronoun objects (main study list, causesent/frames.py PRONOUNS) not scored, on every side.
Usage: [NOPRON=1] python cause_method_tests.py OUTDIR out_A out_B out_C"""
import sys, glob, csv, json
import numpy as np, pandas as pd
from scipy import stats as st
VF = ["verb","trans_intrans","clause","subreddit","clause_hedon","dobj","dobj_ont","nsubj","nsubj_ont","ccomp","ccomp_hedon","nsubj_hedon","dobj_hedon"]
VERBS = ("cause make force compel get induce render trigger spark provoke prompt produce generate create yield ensure guarantee "
         "secure require necessitate demand enable allow permit let help assist facilitate foster promote encourage convince "
         "inspire motivate persuade oblige stimulate tempt intend prevent stop block hinder inhibit discourage save protect "
         "restrain deter blame credit affect influence explain").split()
OBJ_NOT_EFFECT = set("convince persuade encourage motivate inspire tempt oblige blame credit protect save deter restrain discourage intend".split())
PREVENTION = set("prevent stop block hinder inhibit discourage save protect restrain deter".split())
GROUP = {}
for line in open("inputs/word_list_v6.tsv"):
    p = line.rstrip("\n").split("\t"); GROUP[p[0]] = p[1] if len(p) > 1 else ""
import os
PRONOUNS = {"i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "yourselves", "ya", "u", "he", "him", "his",
 "himself", "she", "her", "hers", "herself", "it", "its", "itself", "we", "us", "our", "ours", "ourselves", "they", "them",
 "their", "theirs", "themselves", "em", "'em", "one", "oneself", "this", "that", "these", "those", "which", "who", "whom",
 "whose", "what", "whoever", "whomever", "whatever", "whichever", "everyone", "everybody", "someone", "somebody",
 "anyone", "anybody", "no one", "nobody", "nothing", "everything", "something", "anything", "none"}   # = causesent/frames.py
DATA = os.environ.get("GM_DATA", "data") + "/"   # inputs that contain corpus text (see README)
NOPRON = os.environ.get("NOPRON") == "1"     # variant: pronoun objects not scored (main study's no-pronoun rule, v6)
def nopron(X):
    if NOPRON: X.loc[X.dobj.astype(str).str.lower().isin(PRONOUNS), "dobj_hedon"] = np.nan
    return X
SUFFIX = "_nopron" if NOPRON else ""
outdir = sys.argv[1]; dirs = sys.argv[2:]
files = sorted(f for d in dirs for f in glob.glob(d + "/chunk_*.tsv"))
D = pd.concat([pd.read_csv(f, sep="\t", names=VF, header=None, quoting=csv.QUOTE_MINIMAL, keep_default_na=False, na_values=[""],
               dtype=str, engine="python") for f in files], ignore_index=True)
n_rows = len(D)
for c in ["clause_hedon", "ccomp_hedon", "nsubj_hedon", "dobj_hedon"]: D[c] = pd.to_numeric(D[c], errors="coerce")
D = nopron(D[D.verb.isin(VERBS)].copy())
EX = set("’‘“”´—-–―é:.…\t\n")
D = D[D.clause.astype(str).map(lambda s: all(ord(c) < 128 for c in s if c not in EX))]
stats = json.load(open(DATA + "reddit_sentences_month/pass1_stats.txt"))
counts = {}
for raw in open(DATA + "reddit_sentences_month/word_counts.tsv", "rb"):
    w, c = raw.decode("utf-8")[:-1].rsplit("\t", 1); counts[w] = int(c)
pmw = {v: counts.get(v, 0) * 1e6 / stats["words"] for v in VERBS}
H = pd.read_csv(DATA + "glass_osf/verb_clause_df.csv", index_col=0, low_memory=False)
HER = nopron(H[H.verb == "cause"].copy())
B10 = pd.read_csv(DATA + "val10M_verb_clause_df.csv.gz", index_col=0, low_memory=False)
BASE = nopron(B10[B10.verb != "cause"].copy())
def holm(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); out = np.full(len(p), np.nan); q = p[ok]; o = np.argsort(q); m = len(q); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * q[i])); adj[i] = run
    out[ok] = adj; return out
def cmp(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 30: return dict(diff=np.nan, d=np.nan, p=np.nan)
    t, p = st.ttest_ind(a, b, equal_var=False); sp = np.sqrt(((len(a)-1)*a.var() + (len(b)-1)*b.var()) / (len(a)+len(b)-2))
    return dict(diff=a.mean() - b.mean(), d=(a.mean() - b.mean()) / sp, p=p)
CA = D[D.verb == "cause"]
rows = []
for v in VERBS:
    g = D[D.verb == v]; x = g.dobj_hedon.dropna(); y = g.ccomp_hedon.dropna()
    r = dict(verb=v, group=GROUP.get(v, ""), pmw=round(pmw[v], 3), passes_freq_filter=pmw[v] >= 2, clauses=len(g),
             object_is_effect="no (person/causee or cause)" if v in OBJ_NOT_EFFECT else "yes", prevention=v in PREVENTION,
             dobj_n=len(x), dobj_mean=x.mean() if len(x) >= 30 else np.nan, dobj_sd=x.std() if len(x) >= 30 else np.nan,
             dobj_pct_below5=100 * (x < 5).mean() if len(x) >= 30 else np.nan,
             ccomp_n=len(y), ccomp_mean=y.mean() if len(y) >= 30 else np.nan)
    if v != "cause":
        for tag, ref in (("vs_cause_month", CA.dobj_hedon), ("vs_cause_Glass10M", HER.dobj_hedon), ("vs_baseline", BASE.dobj_hedon)):
            c = cmp(g.dobj_hedon, ref); r.update({f"{tag}_diff": c["diff"], f"{tag}_d": c["d"], f"{tag}_p": c["p"]})
        c = cmp(g.ccomp_hedon, CA.ccomp_hedon); r.update(ccomp_vs_cause_month_diff=c["diff"], ccomp_vs_cause_month_d=c["d"], ccomp_vs_cause_month_p=c["p"])
    rows.append(r)
R = pd.DataFrame(rows)
tested = (R.verb != "cause") & R.passes_freq_filter & (R.dobj_n >= 30)
for tag in ("vs_cause_month", "vs_cause_Glass10M", "vs_baseline"):
    R[f"{tag}_p_holm"] = np.nan; R.loc[tested, f"{tag}_p_holm"] = holm(R.loc[tested, f"{tag}_p"])
tc = (R.verb != "cause") & R.passes_freq_filter & (R.ccomp_n >= 30)
R["ccomp_vs_cause_month_p_holm"] = np.nan; R.loc[tc, "ccomp_vs_cause_month_p_holm"] = holm(R.loc[tc, "ccomp_vs_cause_month_p"])
R["tested"] = tested
refs = pd.DataFrame([
    dict(verb="REFERENCE A: cause, whole month (this run)", dobj_n=CA.dobj_hedon.notna().sum(), dobj_mean=CA.dobj_hedon.mean(), dobj_sd=CA.dobj_hedon.std(),
         dobj_pct_below5=100*(CA.dobj_hedon.dropna() < 5).mean(), ccomp_n=CA.ccomp_hedon.notna().sum(), ccomp_mean=CA.ccomp_hedon.mean()),
    dict(verb="REFERENCE B: cause, Glass's posted output (her 10M words)", dobj_n=HER.dobj_hedon.notna().sum(), dobj_mean=HER.dobj_hedon.mean(),
         dobj_sd=HER.dobj_hedon.std(), dobj_pct_below5=100*(HER.dobj_hedon.dropna() < 5).mean(), ccomp_n=HER.ccomp_hedon.notna().sum(), ccomp_mean=HER.ccomp_hedon.mean()),
    dict(verb="Glass's baseline: all other verbs, her 10M words (clean rerun)", dobj_n=BASE.dobj_hedon.notna().sum(), dobj_mean=BASE.dobj_hedon.mean(),
         dobj_sd=BASE.dobj_hedon.std(), dobj_pct_below5=100*(BASE.dobj_hedon.dropna() < 5).mean(), ccomp_n=BASE.ccomp_hedon.notna().sum(), ccomp_mean=BASE.ccomp_hedon.mean())])
R = pd.concat([R.sort_values("dobj_mean"), refs], ignore_index=True)
R.to_csv(outdir + "/cause_method_vs_cause" + SUFFIX + ".tsv", sep="\t", index=False, float_format="%.6g")
json.dump(dict(chunk_files=len(files), verb_rows_all=n_rows, target_rows_after_filters=len(D)), open(outdir + "/cause_method_info" + SUFFIX + ".json", "w"), indent=1)
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
print(R[["verb","pmw","clauses","dobj_n","dobj_mean","dobj_pct_below5","vs_cause_month_diff","vs_cause_month_d","vs_cause_month_p_holm","vs_cause_Glass10M_p_holm","vs_baseline_d","vs_baseline_p_holm","ccomp_n","ccomp_mean"]].round(3).to_string(index=False))
