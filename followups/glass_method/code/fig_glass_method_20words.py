"""Violin figure for the Glass-method follow-up (7 Dec 2026): the 20 expressions of fig_violins_sufficiency_groups, same three groups
and style, scored with Glass's own cause method (direct object, one Hedonometer word) on AskReddit (Jan 2018, whole month).
Expressions her method cannot score keep their slot, with the reason. Hatched = labelled adaptation (object of the preposition).
Filled marker = significantly different from her baseline (all other verbs, her 10M words; Welch, Holm), hollow = not.
Usage (from followups/glass_method/): python code/fig_glass_method_20words.py [pron|nopron]"""
import sys, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde
sys.path.insert(0, "../.."); import causesent.style  # Helvetica / TeX Gyre Heros
from causesent.palette import band_colour_fn
sys.path.insert(0, "code"); import importlib

var = sys.argv[1] if len(sys.argv) > 1 else "pron"
T = pd.read_csv("results/glass_method_20words_items.tsv", sep="\t"); T = T[T.variant == var].set_index("item")
exec(open("code/glass_method_20words.py").read().split("# ---------------------------------------------------------------- rows")[0])  # constants
import csv
files = sorted(glob.glob(DATA + "verb_rows/out_*/chunk_*.tsv"))
D = pd.concat([pd.read_csv(f, sep="\t", names=VF, header=None, quoting=csv.QUOTE_MINIMAL, keep_default_na=False, na_values=[""], dtype=str, engine="python") for f in files])
D = D[D.verb.isin(SINGLE)]; D = D[D.clause.map(ascii_ok)]
D = pd.DataFrame(dict(item=D.verb, effect=D.dobj.astype(str), score=pd.to_numeric(D.dobj_hedon, errors="coerce")))
M = pd.read_csv(DATA + "multiword_rows.tsv.gz", sep="\t", keep_default_na=False, na_values=[""], dtype={"effect": str, "clause": str})
M = M[M.item.isin(ADAPT) & M.clause.map(ascii_ok)]; M = pd.DataFrame(dict(item=M.item, effect=M.effect.astype(str), score=pd.to_numeric(M.score, errors="coerce")))
R = pd.concat([D, M]).dropna(subset=["score"])
if var == "nopron": R = R[~R.effect.str.lower().isin(PR)]
BASEV = {"pron": 5.654, "nopron": 5.780}[var]
b10 = pd.read_csv(DATA + "val10M_verb_clause_df.csv.gz", index_col=0, low_memory=False); b10 = b10[b10.verb != "cause"]
if var == "nopron": b10 = b10[~b10.dobj.astype(str).str.lower().isin(PR)]
BASEV = b10.dobj_hedon.dropna().mean()

INK, MUTED, GRID, RED = "#0b0b0b", "#52514e", "#e6e5e0", "#8e3fb5"
col = band_colour_fn(BASEV, BASEV)
GROUPS = {"Cause and because": ["cause", "because"],
          "Clearly sufficiency-entailing": SUF, "Clearly not sufficiency-entailing": NOT}
REASON2 = {**REASON, "because": "other measure\n(her clause method)", "compel": "below her\nfrequency filter", "oblige": "below her\nfrequency filter",
           "sufficient for": "not a verb", "enough for": "not a verb", "necessary for": "not a verb",
           "contribute to": "effect not\nthe direct object", "make a difference to": "object always\n'difference'"}
scor = lambda i: i in T.index and bool(T.loc[i, "scorable"])
items, x, gx, pos = [], [], {}, 0.0
for g, its in GROUPS.items():
    a = sorted([i for i in its if scor(i)], key=lambda i: T.loc[i, "mean"]); b = [i for i in its if not scor(i)]; start = pos
    for i in a + b: items.append(i); x.append(pos); pos += 1
    gx[g] = (start, pos - 1); pos += 0.9
x = np.array(x)
fig, ax = plt.subplots(figsize=(20, 9)); HALF = 0.42
for xi, it in zip(x, items):
    if not scor(it):
        ax.text(xi, 5.0, REASON2[it], rotation=90, ha="center", va="center", fontsize=13, color=MUTED, style="italic", bbox=dict(facecolor="white", edgecolor="none", pad=2)); continue
    s = R[R.item == it].score.values; m = s.mean()
    kde = gaussian_kde(s, bw_method=0.25); g = np.linspace(s.min(), s.max(), 300); d = kde(g); d = d / d.max() * HALF
    ax.fill_betweenx(g, xi - d, xi + d, facecolor=col(m), edgecolor=INK, linewidth=0.5, zorder=2, hatch="///" if it in ADAPT else None)
    ax.hlines(m, xi - HALF * 0.9, xi + HALF * 0.9, color=INK, lw=1.6, zorder=3)
    ax.hlines(np.median(s), xi + 0.12 - 0.08, xi + 0.12 + 0.08, color=RED, lw=2.2, zorder=3)
    sig = (it == "cause") or (T.loc[it, "vs_baseline_p_holm"] < 0.05)
    ax.scatter([xi + 0.12], [m], marker="D", s=34, facecolor=RED if sig else "white", edgecolor=INK if sig else RED, linewidths=0.6 if sig else 1.3, zorder=4)
    ax.text(xi, 8.95, f"n = {len(s):,}", ha="center", va="bottom", fontsize=11, color=MUTED)
ax.axhline(BASEV, color=RED, lw=1.0, ls="--", zorder=1)
ax.axhline(5, color=MUTED, lw=0.7, ls=":", zorder=0)
ax.set_xticks(x); ax.set_xticklabels(items, fontsize=20, fontstyle="italic", rotation=30, ha="right", rotation_mode="anchor")
for t, it in zip(ax.get_xticklabels(), items):
    if not scor(it): t.set_color("#9a9994")
_g = list(gx.values())
for (_, e1), (s2, _) in zip(_g[:-1], _g[1:]): ax.vlines((e1 + s2) / 2, 1, 9, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=0)
ax.set_ylim(1, 9.4); ax.set_yticks(range(1, 10)); ax.set_xlim(-0.65, x.max() + 0.65)
ax.set_ylabel("Hedonometer score of the direct object (per clause)", fontsize=13, color=MUTED)
ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
ax.tick_params(colors=MUTED, labelsize=11); ax.tick_params(axis="x", labelsize=20)
h = [Line2D([], [], color=RED, lw=1.0, ls="--"), Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=RED, lw=2.2),
     Line2D([], [], marker="D", color="none", markerfacecolor=RED, markeredgecolor=INK),
     Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor=RED)]
l = [f"Glass's baseline, all other verbs: {BASEV:.2f}", "mean", "median",
     "significantly different from the baseline (Student's t, Holm)", "not significantly different"]
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.055, 0.945), fontsize=15, frameon=False, ncol=3, columnspacing=2.0)
fig.text(0.06, 0.975, "Glass's (2023) own method, her code unchanged, on the 20 expressions: sentiment of the direct object, AskReddit, January 2018 (whole month)"
         + ("" if var == "pron" else "; pronoun objects not scored"), fontsize=13, ha="left", va="top")
fig.subplots_adjust(left=0.06, right=0.995, top=0.83, bottom=0.21)
out = f"results/fig_glass_method_20words_{var}"
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf"); print("saved", out, "baseline", round(BASEV, 3), causesent.style.FONT)
