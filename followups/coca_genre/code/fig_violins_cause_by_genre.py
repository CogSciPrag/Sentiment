"""Violin plot of 'cause' by COCA genre (11 Nov 2026): effect sentiment per line (y) by genre (x).

Lines = the v9 COCA lines of 'cause' (raw scores, noun and verb of the effect averaged, positive and negative forms combined),
with their genre from the COCA reference (results/coca_items_genre.tsv; TV and MOV merged). Leftmost violin = all
genres together. Black bar = mean; short teal bar = median; dashed teal segment = the SAME-GENRE baseline (all other verbs,
COCA, coca_baseline_genre.tsv). Teal triangle at the mean: filled = significantly different from the same-genre baseline
(Welch t-test, Holm over the 8 genres, p < .05), hollow = not. Violin colour = the mean on the red / grey band / green scale
of the other figures (band = lowest to highest of the four corpora's baselines, palette.bounds).
MINIMUM LINES: 20 for this figure (11 Nov 2026: TV/movies has 21 cause lines, fiction 20), not the usual 30.
Usage: python code/fig_violins_cause_by_genre.py [half]   (run from followups/coca_genre/ with the repository root on PYTHONPATH; reads results/)
"""
import sys, textwrap, os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
HERE = Path(__file__).resolve().parent.parent
for f in (HERE.parent / "tools" / "fonts").glob("*.otf"): fm.fontManager.addfont(str(f))
import causesent.style  # Helvetica (TeX Gyre Heros)
from causesent.stats import welch, holm
from causesent.palette import bounds, band_colour_fn

ITEM, MIN_N = "cause", 20
HALFPAGE = len(sys.argv) > 1 and sys.argv[1] == "half"   # 11 Nov 2026: half-page version, 6.3 x 4.3 in (A4 text width)
FS = dict(tick=6.8, n=6, ylab=7.5, yt=7, leg=6.3, title=8.5, foot=5.4, ms=22, wrap=178) if HALFPAGE else dict(tick=10.5, n=8, ylab=10, yt=9.5, leg=8, title=11.5, foot=7, ms=50, wrap=215)
INK, MUTED, GRID, TEAL = "#0b0b0b", "#52514e", "#e6e5e0", "#1a9e8f"
LO, HI = bounds("raw"); col = band_colour_fn(LO, HI)
ORDER = ["SPOK", "TV/MOV", "FIC", "MAG", "NEWS", "BLOG", "WEB", "ACAD"]
NAME = {"ALL": "All genres", "SPOK": "Spoken", "TV/MOV": "TV and\nmovies", "FIC": "Fiction", "MAG": "Magazines",
        "NEWS": "Newspapers", "BLOG": "Blogs", "WEB": "Other web\npages", "ACAD": "Academic"}
T = pd.read_csv(HERE / "results" / "coca_items_genre.tsv", sep="\t"); B = pd.read_csv(HERE / "results" / "coca_baseline_genre.tsv", sep="\t")
for D in (T, B): D["genre"] = D.genre.replace({"TV": "TV/MOV", "MOV": "TV/MOV"})
T = T[T.item == ITEM]
V = {"ALL": T.agg_score.values, **{g: T[T.genre == g].agg_score.values for g in ORDER}}
BL = {"ALL": B.agg_score.values, **{g: B[B.genre == g].agg_score.values for g in ORDER}}
assert len(V["ALL"]) == 286 and len(BL["ALL"]) == 5197
rows = []
for g in ["ALL"] + ORDER:
    v, b = V[g], BL[g]; assert len(v) >= MIN_N, (g, len(v))
    d, lo, hi, p, dd = welch(v, b)
    rows.append(dict(genre=g, n=len(v), mean=v.mean(), median=np.median(v), baseline_n=len(b), baseline=b.mean(),
                     diff=d, ci_low=lo, ci_high=hi, p=p, cohens_d=dd))
R = pd.DataFrame(rows); R["p_holm"] = np.nan
R.loc[R.genre != "ALL", "p_holm"] = holm(R.loc[R.genre != "ALL", "p"].values)
R.loc[R.genre == "ALL", "p_holm"] = R.loc[R.genre == "ALL", "p"]

cats = ["ALL"] + ORDER; x = np.r_[0, np.arange(1, len(ORDER) + 1) + 0.4]
fig, ax = plt.subplots(figsize=(6.3, 4.3) if HALFPAGE else (10.5, 6.6)); HALF = 0.38
for xi, g in zip(x, cats):
    v = V[g]; r = R.set_index("genre").loc[g]
    kde = gaussian_kde(v, bw_method=0.3)
    gy = np.linspace(v.min(), v.max(), 300); d = kde(gy); d = d / d.max() * HALF
    ax.fill_betweenx(gy, xi - d, xi + d, facecolor=col(r["mean"]), edgecolor=INK, linewidth=0.5, zorder=2)
    ax.hlines(r["mean"], xi - HALF * 0.85, xi + HALF * 0.85, color=INK, lw=1.2 if HALFPAGE else 1.6, zorder=3)
    ax.hlines(r["median"], xi + 0.16 - 0.07, xi + 0.16 + 0.07, color=TEAL, lw=1.8 if HALFPAGE else 2.4, zorder=4)
    ax.hlines(r["baseline"], xi - HALF - 0.04, xi + HALF + 0.04, color=TEAL, lw=1.2, ls=(0, (3, 2)), zorder=4)
    sig = r["p_holm"] < 0.05
    ax.scatter([xi - 0.16], [r["mean"]], marker="^", s=FS["ms"], zorder=5,
               facecolor=TEAL if sig else "white", edgecolor=INK if sig else TEAL, linewidths=0.6 if sig else 1.3)
    ax.text(xi, -0.125 if HALFPAGE else -0.09, f"n = {int(r['n'])}", ha="center", va="top", fontsize=FS["n"], color=MUTED, transform=ax.get_xaxis_transform())
ax.axvline(0.7, color=MUTED, lw=0.7, ls=":", zorder=0)
ax.axhline(5, color=MUTED, lw=0.7, ls=":", zorder=0)
ax.set_xticks(x); ax.set_xticklabels([NAME[g] for g in cats], fontsize=FS["tick"])
ax.set_xlim(-0.6, x[-1] + 0.6); ax.set_ylim(1, 9.6); ax.set_yticks(range(1, 10))
ax.set_ylabel("Hedonometer score of the effect (per line)", fontsize=FS["ylab"], color=MUTED)
ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.tick_params(colors=MUTED, labelsize=FS["yt"])
h = [Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=TEAL, lw=2.4), Line2D([], [], color=TEAL, lw=1.2, ls=(0, (3, 2))),
     Line2D([], [], marker="^", color="none", markerfacecolor=TEAL, markeredgecolor=INK),
     Line2D([], [], marker="^", color="none", markerfacecolor="white", markeredgecolor=TEAL)]
l = ["mean of cause", "median of cause", "baseline: all other verbs in the same genre",
     "significantly different from the same-genre baseline (Holm)", "not significantly different (Holm)"]
ax.legend(h, l, loc="upper left", fontsize=FS["leg"], frameon=True, framealpha=1, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2, edgecolor="none", ncol=2).set_zorder(10)
ax.set_title("Effect sentiment of cause in COCA, by genre (raw scores)", fontsize=FS["title"], loc="left")
foot = ("Violin = distribution of the line scores of cause in that genre (kernel density, all violins drawn to the same width); each line = noun and verb of the effect "
        "averaged, positive and negative forms combined, same lines as in the COCA results (286 lines). Genre from the COCA reference of each line (TV and movies merged). "
        f"Colour of the violin = its mean: grey = between the lowest and highest of the four corpora's baselines ({LO:.2f}–{HI:.2f}), fading to red below and to green above; "
        "dotted line = 5. Welch t-test against the same genre's baseline, Holm-corrected over the eight genres. Minimum 20 lines per genre in this figure "
        "(TV and movies 21, fiction 20); elsewhere 30.")
fig.text(0.01, 0.01, textwrap.fill(foot, FS["wrap"]), fontsize=FS["foot"], color=MUTED, va="bottom")
fig.subplots_adjust(*( (0.085, 0.995, 0.93, 0.28) if HALFPAGE else (0.08, 0.99, 0.93, 0.2) )[:1], right=(0.995 if HALFPAGE else 0.99), top=0.93, bottom=(0.255 if HALFPAGE else 0.2))
out = str(HERE / "results" / ("fig_violins_cause_by_genre_raw_halfpage.png" if HALFPAGE else "fig_violins_cause_by_genre_raw.png"))
fig.savefig(out, dpi=200); fig.savefig(out.replace(".png", ".pdf"))
R.to_csv(out.replace(".png", ".tsv"), sep="\t", index=False, float_format="%.5g")
print(R.round(4).to_string(index=False))
