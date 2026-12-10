# *because* with Glass's own *because* method (footnote to Section 3.1.3)

Glass's (2023, §8) method for *because*, with her functions unchanged (`get_sconj`, `get_hedon_sent`,
`get_hedon_word`, via [`../../glass_replication/glass_pipeline.py`](../../glass_replication/glass_pipeline.py)), on
every sentence of r/AskReddit, January 2018. `get_sconj` finds a subordinating conjunction and splits the sentence
into a main clause (the effect) and a subordinate clause (the cause); each clause scores the mean Hedonometer score of
its words outside the neutral band (4–6). *because* is compared with all other subordinating conjunctions.

## Results (`results/`)

| File | Contents |
|---|---|
| `because_tests.tsv` | *because* (all rows, as in her paper; *because* + clause; *because of*) against all other conjunctions: means, Student's t (her test), Welch's t, Cohen's d, % below 5 |
| `sconj_counts.tsv` | rows per conjunction |
| `info.json` | row counts before and after her non-ASCII filter |
| `check_10M_vs_paper.txt` | the same code on her first 10 million words, against the figures in her paper |

The footnote's numbers are the first row of `because_tests.tsv`: main clauses of *because* 5.67 (n = 146,991) against
5.84 for the other conjunctions (n = 904,060), Cohen's d = −0.14. On her first 10 million words the code gives her
paper's figures (5.70 vs 5.89).

## How the results were produced

These steps need the Reddit month (see the main README) and spaCy 3.6.0 with `en_core_web_sm` 3.6.0.

1. `code/sentences.py PARTS… OUT.txt.gz`: her comment loop and sentence splitting over the whole month, keeping the
   sentences her code scores (at least 5 words).
2. `code/sconj_month.py SENTENCES.txt.gz OUTDIR SHARD NSHARDS`: her `get_sconj` rows, one file per chunk. Sentences are
   parsed in batches and the NER component is skipped; `code/check_equivalence.py` confirms that the output is identical
   to her per-sentence calls with the full pipeline.
3. `code/analyse.py ROWDIR OUTDIR`: her non-ASCII filter and her comparisons; writes the three result files.
4. `code/cutoff_10M.py` and `code/check_10M.py`: the check against her paper on her first 10 million words.
