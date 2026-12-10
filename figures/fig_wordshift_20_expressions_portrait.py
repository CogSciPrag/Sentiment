"""Word shifts for the 20 expressions of the main comparison, one small panel each, A4 portrait (Figure 3 of the paper:
`python figures/fig_wordshift_20_expressions_portrait.py 10 band`).

Method (Dodds et al. 2011; Reagan et al. 2017), as in fig_wordshift.py: the reference is the baseline of all other
verbs; the contribution of word i is (h_i - h_ref) * (p_i - p_ref,i), as % of |h_expr - h_ref|, where p are word
frequencies among the scored effect words (N and V keys, i.e. the words looked up in the lexicon) and h are Hedonometer
scores. Averages are over effect words (tokens). Corpora are weighted equally (25% each). A corpus with fewer than 30
scored effect words for an expression is left out of that panel, and of its reference, and the remaining corpora are
weighted equally. With 'band', Hedonometer words scoring 4-6 are dropped from the expressions and the reference alike.

This script was rebuilt in December 2026 from the description of the original (which was not saved); it reproduces
the top-10 words of every panel of the paper's figure, in the same order (axis ticks and font sizes may differ
slightly from the paper's version).

Input: data/results/extra/all_lines.pkl (step 10). Output: data/figures/fig_wordshift_20_expressions_<tag>_<scoring>
_portrait_top<TOP>.png/.pdf and a .tsv with the words, contributions and corpora used.
Usage: python figures/fig_wordshift_20_expressions_portrait.py [TOP (default 10)] [band|raw (default band)]
"""
import sys, textwrap
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import Counter
from causesent import config
import causesent.style  # Helvetica
from causesent.scoring import H

TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SC = sys.argv[2] if len(sys.argv) > 2 else "band"
LEX = {w: h for w, h in H.items() if not (SC == "band" and 4 <= h <= 6)}
A = pd.read_pickle(config.RESULTS / "extra" / "all_lines.pkl"); config.ensure_dirs()
BASE = "BASELINE (other verbs)"; COR = ["ententen21", "bnc", "coca", "reddit"]; MIN_TOK = 30
NAME = {"ententen21": "enTenTen21", "bnc": "BNC", "coca": "COCA", "reddit": "AskReddit"}
COLS = ["N_keys", "V_keys"]
INK, MUTED = "#0b0b0b", "#52514e"
C_HAPPY_MORE, C_HAPPY_LESS, C_SAD_MORE, C_SAD_LESS = "#1b7837", "#a6d49f", "#b2182b", "#f1a99b"
GROUPS = [("Cause and because", [("cause", "cause"), ("because (clause)", "because")]),
          ("Clearly sufficiency-entailing", [(k, k) for k in ["force", "make", "compel", "oblige", "sufficient for",
                                                              "enough for", "produce", "ensure", "guarantee"]]),
          ("Clearly not sufficiency-entailing", [(k, k) for k in ["contribute to", "permit", "let", "allow", "influence",
                                                                  "enable", "encourage", "necessary for", "make a difference to"]])]


def per_corpus(item):
    """Word distribution of each corpus and its number of scored effect words."""
    ps, ns = {}, {}
    for c in COR:
        D = A[(A.corpus == c) & (A.item == item)]; cnt = Counter()
        for col in COLS:
            for s in D[col].dropna(): cnt.update(w for w in str(s).split() if w in LEX)
        t = sum(cnt.values()); ns[c] = t; ps[c] = {w: n / t for w, n in cnt.items()} if t else {}
    return ps, ns


def avg(ps, cs):
    """Equal-weight average of the word distributions of the corpora cs."""
    return {w: sum(ps[c].get(w, 0) for c in cs) / len(cs) for w in set().union(*[ps[c] for c in cs])}


PB, _ = per_corpus(BASE)


def shift(item):
    ps, ns = per_corpus(item); keep = [c for c in COR if ns[c] >= MIN_TOK]
    if not keep: return None
    pc, pr = avg(ps, keep), avg(PB, keep)
    hc = sum(p * LEX[w] for w, p in pc.items()); hr = sum(p * LEX[w] for w, p in pr.items())
    rows = [dict(word=w, h=LEX[w], p_expr=pc.get(w, 0), p_ref=pr.get(w, 0),
                 contribution_pct=(LEX[w] - hr) * (pc.get(w, 0) - pr.get(w, 0)) / abs(hc - hr) * 100) for w in set(pc) | set(pr)]
    df = pd.DataFrame(rows); df = df.reindex(df.contribution_pct.abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df, hc, hr, keep


def nice(x):
    """Largest 'nice' number (1, 1.5, 2, 2.5, 3, 5, 8 x 10^k) not above x."""
    if x <= 0: return 1
    k = 10 ** np.floor(np.log10(x)); best = k
    for m in (1, 1.5, 2, 2.5, 3, 5, 8, 10):
        if m * k <= x: best = m * k
    return best


def panel(ax, df, name):
    d = df.head(TOP).iloc[::-1]; y = np.arange(len(d)); v = d.contribution_pct.values
    happy = d.h.values > HR[name]; more = d.p_expr.values > d.p_ref.values
    col = [(C_HAPPY_MORE if m else C_HAPPY_LESS) if h else (C_SAD_MORE if m else C_SAD_LESS) for h, m in zip(happy, more)]
    ax.barh(y, v, color=col, edgecolor=INK, lw=0.3, height=0.8)
    span = max(abs(v).max(), 1e-9)
    for yi, vi, w in zip(y, v, d.word):
        ax.text(vi + (0.02 if vi >= 0 else -0.02) * span * 2, yi, w, va="center", ha="left" if vi >= 0 else "right", fontsize=LBL)
    lo, hi = min(0, v.min()), max(0, v.max()); pad = 0.45 * (hi - lo)
    ax.set_xlim(lo - (pad if lo < 0 else 0.08 * (hi - lo)), hi + (pad if hi > 0 else 0.08 * (hi - lo)))
    L = nice(max(abs(lo), abs(hi)))
    ticks = [t for t in (-L, 0, L) if lo - 1e-9 <= t <= hi + 1e-9] or [0]
    if len(ticks) == 2 and 0 in ticks: ticks = sorted(set(ticks) | {ticks[0] / 2 if ticks[0] else ticks[1] / 2})
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    ax.axvline(0, color=INK, lw=0.6); ax.set_yticks([]); ax.set_ylim(-0.7, len(d) - 0.3)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=TCK, colors=MUTED, length=2)
    ax.set_title(name, fontsize=TTL, loc="left", fontweight="bold", pad=3)


LBL, TTL, TCK = (8 if TOP <= 7 else 6.8), 9.5, 6.5
fig = plt.figure(figsize=(8.27, 11.69))                                      # A4 portrait
gs = fig.add_gridspec(7, 3, left=0.04, right=0.98, top=0.905, bottom=0.115, hspace=0.42, wspace=0.16)
HR, rows, left_out = {}, [], []
slots = [(0, 0), (0, 1)] + [(r, c) for r in range(1, 4) for c in range(3)] + [(r, c) for r in range(4, 7) for c in range(3)]
items = [it for _, its in GROUPS for it in its]
for (item, name), (r, c) in zip(items, slots):
    res = shift(item); ax = fig.add_subplot(gs[r, c])
    if res is None: ax.set_axis_off(); continue
    df, hc, hr, keep = res; HR[name] = hr; panel(ax, df, name)
    if len(keep) < len(COR): left_out.append(f"{name} (excl. {', '.join(NAME[x] for x in COR if x not in keep)})")
    rows.append(df.head(TOP).assign(expression=name, rank=range(1, min(TOP, len(df)) + 1), mean=hc, baseline=hr, corpora_used=",".join(keep)))
kax = fig.add_subplot(gs[0, 2]); kax.set_axis_off()
kax.legend(handles=[Patch(fc=C_HAPPY_MORE, ec=INK, lw=0.3, label="happy word, used more:\nhappier than the baseline average,\nmore frequent here than with other verbs\n(raises the score)"),
                    Patch(fc=C_HAPPY_LESS, ec=INK, lw=0.3, label="happy word, used less:\nhappier than the baseline average,\nless frequent here than with other verbs\n(lowers the score)"),
                    Patch(fc=C_SAD_MORE, ec=INK, lw=0.3, label="sad word, used more:\nsadder than the baseline average,\nmore frequent here than with other verbs\n(lowers the score)"),
                    Patch(fc=C_SAD_LESS, ec=INK, lw=0.3, label="sad word, used less:\nsadder than the baseline average,\nless frequent here than with other verbs\n(raises the score)")],
           loc="upper left", bbox_to_anchor=(0.0, 1.32), fontsize=5.2, frameon=False, labelspacing=0.6, handlelength=1.2, borderaxespad=0)
band = "neutral band (4–6) removed; " if SC == "band" else ""
fig.suptitle("Which effect words drive the score of 20 expressions? Word shifts, effect nouns and verbs combined\n"
             f"({band}corpora weighted equally; reference = all other verbs)", fontsize=10, y=0.975)
foot = (f"Each panel: the {TOP} words contributing most to the difference between the expression's mean effect score and that of all other verbs; "
        "bars right of 0 make the effects happier than the baseline, bars left sadder. Each panel has its own x-axis (contribution as % of |difference|); "
        "where an expression's mean is close to the baseline single words account for large percentages, so compare words within a panel, not bar lengths "
        "across panels. " + ("Hedonometer words scoring between 4 and 6 are dropped (neutral band removed), for the expressions and the reference alike. " if SC == "band" else "")
        + "Corpora are weighted equally (25% each); a corpus with fewer than 30 scored effect words for an expression is left out of that panel (and its "
        "reference), the rest weighted equally. Averages are over effect words (tokens). because = because (clause); make = causative frames only."
        + (" Panels based on fewer than four corpora: " + "; ".join(left_out) + "." if left_out else ""))
fig.text(0.04, 0.012, textwrap.fill(foot, 190), fontsize=6.3, color=MUTED, va="bottom")
out = str(config.FIGURES / f"fig_wordshift_20_expressions_NV_combined_{SC}_portrait_top{TOP}")
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
pd.concat(rows)[["expression", "rank", "word", "h", "p_expr", "p_ref", "contribution_pct", "mean", "baseline", "corpora_used"]].to_csv(
    out + ".tsv", sep="\t", index=False, float_format="%.5g")
print("saved", out, "| panels based on fewer than four corpora:", "; ".join(left_out) or "none")
