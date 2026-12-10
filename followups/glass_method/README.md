# Glass's own method on the 20 expressions (Section 3.1.3, Figure 9)

Glass's (2023) *cause* method, with her code unchanged, applied to the 20 expressions of the paper's main comparison.
Her functions are those in [`../../glass_replication/glass_pipeline.py`](../../glass_replication/glass_pipeline.py),
copied from her OSF project (<https://osf.io/mv5gk/>); that file's header lists two changes, neither of which alters
the output. Data: r/AskReddit, January 2018, the whole month, after her
comment filters and sentence splitting (4,524,771 comments). Parser: spaCy 3.6.0 with `en_core_web_sm` 3.6.0.
Lexicon: labMT-en-v2, her list.

Her method splits each sentence into clauses, keeps clauses with exactly one verb, and scores the verb's direct object
as one Hedonometer word (its lemma). Of the 18 new expressions, 11 can be scored this way. The other seven cannot:
*sufficient for*, *enough for* and *necessary for* have no verb for her code (copular *be* is tagged AUX); *compel* and
*oblige* fall below her frequency filter (2 per million words); the direct object of *contribute to* is what is
contributed, not the effect; *make a difference to* is counted as *make* with the object *difference*.
*because* is scored with her separate *because* method (see [`../because_glass_method/`](../because_glass_method/)).

## Results (`results/`)

| File | Contents |
|---|---|
| `glass_method_20words_items.tsv` | per expression: n, mean, % below 5, comparison with *cause* and with her baseline (Student's t, as in her code; Holm), or the reason it cannot be scored; with pronoun objects kept (her method) and left out |
| `glass_method_20words_groups.tsv` | sufficiency-entailing vs not, at the level of expressions |
| `glass_method_20words_report.txt` | everything above in one report |
| `cause_method_vs_cause.tsv` | the same measure for every single-word verb of the 101 expressions, with her frequency filter (from step 4 below) |
| `because_method_vs_because.tsv` | her *because* method for the connectives (from step 5 below) |
| `classification_101.tsv` | which of the 101 expressions each of her two methods can score, and why not |

Main numbers (pronoun objects kept, as in her method): *cause* 3.91 (n = 4,076), against her baseline of all other
verbs 5.65; every scorable expression is significantly more positive than *cause* (Holm p ≤ 5.3 × 10⁻¹⁰; Cohen's d 0.91
to 1.66). Sufficiency-entailing 5.78 vs not 5.58, a difference of +0.20 in the direction opposite to the prediction.
The paper reports Student's t over the 11 expressions (t(9) = 2.45, p = .037; 95% CI [0.02, 0.39]) and the exact
permutation test (p = .03); the report gives the same comparison with Welch's t (p = .032).

## How the results were produced

Inputs that contain Reddit text are read from `data/` in this folder (or the folder in `GM_DATA`) and are not in the
repository. Run from this folder with `GR=<repository root>` and `PYTHONPATH=<repository root>`.

1. `code/select.py`, `code/select_D.py`: from the month's sentences (step 2 of the main pipeline,
   `data/reddit_sentences_month/sentences/*.gz`), keep those that contain a form of a target verb
   (`code/count_forms.py`); writes `data/sents_A.txt` … `data/sents_D.txt`.
2. `code/verb_month.py SENTS OUTDIR SHARD NSHARDS`: her `get_clauses`, `get_verb` and scoring functions on those
   sentences; writes her verb rows to `data/verb_rows/out_<part>/chunk_*.tsv`. Sentences are parsed in batches and the
   NER component is skipped; neither changes her functions' output.
3. `code/multiword.py OUT ROWDIRS…`: rows for the multiword verbs (`data/multiword_rows.tsv.gz`). For *contribute to*
   and *make a difference to* these rows only document why her method cannot score them.
4. `code/cause_method_tests.py OUTDIR ROWDIRS…`: every single-word verb against *cause*, with her frequency filter;
   writes `cause_method_vs_cause.tsv`. Also needs `data/reddit_sentences_month/` (word counts), her posted output
   `data/glass_osf/verb_clause_df.csv` (from her OSF project) and `data/val10M_verb_clause_df.csv.gz` (her pipeline on
   her first 10 million words, made with [`../../glass_replication/`](../../glass_replication/)).
5. `code/because_method_tests.py`: her *because* method on the connectives; reads the rows of
   [`../because_glass_method/`](../because_glass_method/) via `code/load_sconj.py` (`data/because_rows/`).
6. `python code/glass_method_20words.py`: the tables and report above.
7. `python code/fig_glass_method_20words.py pron`: Figure 9 (`results/fig_glass_method_20words_pron.png` / `.pdf`);
   `nopron` draws the version without pronoun objects.

Check: re-running step 6 on the original rows reproduces the three result files byte for byte.
