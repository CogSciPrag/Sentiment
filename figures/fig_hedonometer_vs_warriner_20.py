"""Hedonometer vs Warriner et al. (2013) valence, restricted to the 20 expressions of the sufficiency comparison
(cause and because; 9 clearly sufficiency-entailing; 9 clearly not sufficiency-entailing). Same layout as
fig7_hedonometer_vs_warriner (one panel per corpus, one point per expression, dashed line = equal scores),
but in a 2x2 grid, each expression has its own colour (no group colouring) and every expression is labelled (labels placed with adjustText if installed). Spearman rho is over these 20 expressions.
Input: data/results/extra/word_stats.tsv (step 10). Output: data/figures/fig7_hedonometer_vs_warriner_20.png/.pdf
Usage: python figures/fig_hedonometer_vs_warriner_20.py     (11 Nov 2026, Dean)
"""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from causesent import config
import causesent.style  # Helvetica

config.ensure_dirs(); out = str(config.FIGURES / "fig7_hedonometer_vs_warriner_20.png")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
GROUPS = {"Cause and because": (["cause", "because (clause)"], "#0b0b0b"),
          "Clearly sufficiency-entailing": (["compel", "enough for", "ensure", "force", "guarantee", "make", "oblige", "produce",
                                             "sufficient for"], "#2b6cd4"),
          "Clearly not sufficiency-entailing": (["allow", "contribute to", "enable", "encourage", "influence", "let",
                                                 "make a difference to", "necessary for", "permit"], "#e07b00")}
ITEMS = [i for its, _ in GROUPS.values() for i in its]
# one colour per expression (no group colouring; 11 Nov 2026, Dean): cause and because black/grey, the rest from tab20,
# taking the dark shades first and then the light ones so neighbouring colours differ
_t20 = plt.get_cmap("tab20").colors; _pal = list(_t20[0::2]) + list(_t20[1::2])
_pal = [c for k, c in enumerate(_pal) if k not in (7, 17)]          # drop tab20's greys (kept for because)
import colorsys
def _textcol(c):   # darken light colours for label text so it stays readable (points keep the original colour)
    r, g, b = matplotlib.colors.to_rgb(c); h, l, sat = colorsys.rgb_to_hls(r, g, b)
    return colorsys.hls_to_rgb(h, min(l, 0.38), sat)
COL = {"cause": "#0b0b0b", "because (clause)": "#7a7a7a", **{it: _pal[k] for k, it in enumerate(ITEMS[2:])}}
LAB = {"because (clause)": "because"}
MK = {"ententen21": ("o", "enTenTen21"), "bnc": ("s", "BNC"), "reddit": ("D", "AskReddit Jan 2018"), "coca": ("^", "COCA")}
LO, HI = 3.9, 6.3

S = pd.read_csv(config.RESULTS / "extra" / "word_stats.tsv", sep="\t")
S = S[S.item.isin(ITEMS) & (S.n >= 30)]
fig, axes = plt.subplots(2, 2, figsize=(14, 14.6))
for ax, (c, (mk, name)) in zip(axes.flat, MK.items()):
    h = S[(S.corpus == c) & (S.scoring == "raw")].set_index("item")["mean"]
    w = S[(S.corpus == c) & (S.scoring == "war")].set_index("item")["mean"]
    j = pd.concat([h, w], axis=1, keys=["h", "w"]).dropna()
    ax.plot([LO, HI], [LO, HI], color=MUTED, lw=0.7, ls="--", zorder=1)
    texts = []
    for it, r in j.iterrows():
        ax.scatter(r.h, r.w, marker=mk, s=48, facecolor=COL[it], edgecolor=INK, linewidths=0.5, zorder=3)
        texts.append(ax.text(r.h, r.w, LAB.get(it, it), fontsize=9.5, fontstyle="italic", color=_textcol(COL[it]), zorder=4))
    ax.set_xlim(LO, HI); ax.set_ylim(LO, HI); ax.set_aspect("equal")
    try:    # adjustText (pip install adjustText) moves the labels apart; without it they sit on the points
        from adjustText import adjust_text
        adjust_text(texts, x=list(j.h), y=list(j.w), ax=ax, expand=(1.3, 1.6), force_text=(0.4, 0.6),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    except ImportError:
        pass
    ax.grid(color=GRID, lw=0.6)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("Hedonometer (labMT), raw", fontsize=10, color=MUTED); ax.set_ylabel("Warriner et al. (2013) valence", fontsize=10, color=MUTED)
    ax.set_title(f"{name}: {len(j)} expressions, Spearman ρ = {spearmanr(j.h, j.w)[0]:.2f}", fontsize=12, loc="left")
fig.text(0.01, 0.015, "Each point = one expression's mean effect score (combined N+V, same lines, same frame rules). Dashed line = equal scores.\n"
         "Both scales run 1–9 with 5 neutral. make: causative frames only. because = 'because (clause)'.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3.5)
fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.05); fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight", pad_inches=0.05)
print(out)
