# *cause* by COCA genre (Figure 2)

COCA is the only one of the four corpora whose lines carry a genre label (in the reference, e.g.
`2019 SPOK CBS_Morning`). This analysis splits the COCA results of the main run by genre, with TV and MOV merged into
one genre (TV/MOV). Scores are those of the main run: raw Hedonometer scores, noun and verb of the effect, positive and
negative forms combined.

## Results (`results/`)

| File | Contents |
|---|---|
| `coca_items_genre.tsv` | one row per scored COCA line of a studied expression: item, genre, COCA reference, frame, polarity, scores (no corpus text) |
| `coca_baseline_genre.tsv` | the same for the baseline of all other verbs |
| `coca_genre_by_item.tsv` | per expression: n and mean; difference from the whole baseline and from a genre-matched baseline; n and difference per genre (where the expression has at least 30 lines in that genre); test of the expression × genre interaction (OLS, genres with at least 30 lines; Holm over the testable expressions) |
| `fig_violins_cause_by_genre_raw.tsv` | the numbers in Figure 2: *cause* against its same-genre baseline in each genre (Welch's t-test, Holm over the eight genres) |

Main numbers: *cause* is below its same-genre baseline in all eight genres (differences −0.75 to −1.67; largest Holm
p = .036, fiction). The gap does not vary by genre (interaction over the six genres with at least 30 *cause* lines:
F = 0.78, p = .56). A genre-matched baseline changes *cause*'s gap by less than 0.01.

## Re-running

From the files in `results/` (no corpus access needed). Run from this folder, with the repository root on
`PYTHONPATH`:

```bash
cd results && python ../code/stats.py && cd ..                  # coca_genre_by_item.tsv
gunzip -k ../../released/results/pvalues_all.tsv.gz             # the figure reads the corpus baselines from here
CAUSESENT_DATA=../../released PYTHONPATH=../.. python code/fig_violins_cause_by_genre.py          # Figure 2
CAUSESENT_DATA=../../released PYTHONPATH=../.. python code/fig_violins_cause_by_genre.py half     # half-page version
```

Both steps reproduce the files in `results/` exactly.

From the corpus (needs the COCA samples, see the main README): run the main pipeline up to step 6 for COCA, then, with
`CAUSESENT_DATA` set to that data folder, `code/genre.py` joins each scored COCA record to its concordance row
(`work/coca_prepared.txt`) to recover its reference, and `code/split.py` scores the lines with the pipeline's own
functions and writes the two line tables. `split.py` prints a check against the main results (*cause*: n = 286,
mean 4.2593; baseline: n = 5,197, mean 5.6080).
