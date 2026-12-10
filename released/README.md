# Released results

`results/pvalues_all.tsv.gz` is the main results table of the run reported in the paper (3 November 2026): for every
scoring × corpus × measure × polarity × baseline type × expression, the number of scored lines, the mean, the baseline,
the difference with its 95% CI, p, Cohen's d and the Holm-corrected p. It contains no corpus text.

To use it with the figure scripts, unpack it and point `CAUSESENT_DATA` at this folder:

```bash
gunzip -k released/results/pvalues_all.tsv.gz
export CAUSESENT_DATA=released
```

Scripts that also need the per-line scores (`results/lines_<scoring>.pkl`) need the output of steps 3–9 of the
pipeline (see the main README).
