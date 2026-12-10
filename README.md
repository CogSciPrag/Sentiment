# Cause and Sentiment

This project investigates the sentiment profile of causal words; in particular, why *cause* prefers
negative-sentiment effects.

Code for a corpus study of the sentiment of the effects that causal expressions introduce.

Glass (2023) found that the verb *cause* favours negative-sentiment complements (*cause problems*, *cause damage*),
and explained this by combining a causal-sufficiency condition on *cause* with the Anna Karenina Principle. That
explanation predicts that other expressions of sufficiency favour negative effects too. This study measures the
sentiment of the effects of 101 expressions (99 causal expressions and 2 correlational ones as a non-causal
comparison) in four corpora. The main comparison is between nine expressions that intuitively entail sufficiency
(*compel*, *enough for*, *ensure*, *force*, *guarantee*, *make*, *oblige*, *produce*, *sufficient for*) and nine that do
not (*allow*, *contribute to*, *enable*, *encourage*, *influence*, *let*, *make a difference to*, *necessary for*,
*permit*). Their effects are equally positive on average (5.73 and 5.72 on the Hedonometer's 1–9 scale, each corpus
weighted equally), while the effects of *cause* average 4.12, about 1.6 points below both groups.

**Contents:** [Analyses in the paper](#analyses-in-the-paper) · [What the code does](#what-the-code-does) · [Data](#data) · [Installation](#installation) ·
[Running the analysis](#running-the-analysis) · [Scoring rules](#scoring-rules) ·
[The Glass replication](#the-glass-replication) · [Repository layout](#repository-layout) ·
[Outputs](#outputs) · [Reproducibility notes](#reproducibility-notes) · [References](#references) · [Licence](#licence)

## Analyses in the paper

| In the paper | Script |
|---|---|
| Figure 1; the group comparison in Section 3 (means, Welch's t-test, permutation test, mixed-effects model, corpus interaction, equivalence test) | [`figures/fig_violins_sufficiency_groups_bigY.py`](figures/fig_violins_sufficiency_groups_bigY.py) `raw nolabels`; [`figures/analysis_sufficiency_groups.py`](figures/analysis_sufficiency_groups.py) |
| Figure 2 (*cause* by COCA genre) | [`followups/coca_genre/`](followups/coca_genre/) |
| Table 1 (*cause*, *make*, *force*, *let*) | [`figures/analysis_sufficiency_groups.py`](figures/analysis_sufficiency_groups.py) (section 8b of its output) |
| Figure 3 (word shifts) | [`figures/fig_wordshift_20_expressions_portrait.py`](figures/fig_wordshift_20_expressions_portrait.py) `10 band` |
| Figure 4, and the comparisons scoring only nouns or only verbs (*cause* against the other expressions; sufficiency-entailing against not) | [`figures/fig_violins_sufficiency_groups_N_V_combined.py`](figures/fig_violins_sufficiency_groups_N_V_combined.py) `raw`; [`figures/analysis_cause_onlyN_onlyV.py`](figures/analysis_cause_onlyN_onlyV.py), [`figures/analysis_cause_onlyN_onlyV_per_corpus.py`](figures/analysis_cause_onlyN_onlyV_per_corpus.py) |
| Figure 5 (all expressions) | [`figures/fig_effect_sentiment_portrait.py`](figures/fig_effect_sentiment_portrait.py) `raw` |
| Figure 6 (pairwise differences) | [`figures/fig_pairwise_matrix.py`](figures/fig_pairwise_matrix.py) |
| Figure 7 (neutral band removed; Warriner et al. norms) | [`figures/fig_violins_sufficiency_groups_bigY.py`](figures/fig_violins_sufficiency_groups_bigY.py) `band nolabels` and `war nolabels` |
| Figure 8 (Hedonometer vs Warriner et al.) | [`figures/fig_hedonometer_vs_warriner_20.py`](figures/fig_hedonometer_vs_warriner_20.py) |
| Section 3.1.3 and Figure 9 (Glass's own method on the 20 expressions) | [`followups/glass_method/`](followups/glass_method/) |
| *because* with Glass's *because* method (footnote to Section 3.1.3) | [`followups/because_glass_method/`](followups/because_glass_method/) |
| Tables 2 and 3 (frames and scoring rules) | [`docs/scoring_rules.md`](docs/scoring_rules.md) |

The scripts in `figures/` read the results of steps 9 and 10 below (`data/results/`). The main results table,
`pvalues_all.tsv`, is included in [`released/results/`](released/).

## What the code does

1. **Samples** lines for each expression from four corpora (enTenTen21, BNC, COCA, r/AskReddit).
2. **Parses** each line with spaCy and finds the studied expression.
3. **Finds the effect** the expression introduces (its object, its complement, or, for *result from*, *because of*
   etc., the phrase before it), tags the construction ("frame"), and **scores** the effect word by word with the
   Hedonometer (labMT-en-v2, the list Glass used: 1 = sad, 9 = happy, 5 = neutral).
4. **Compares** each expression with a baseline of all other lexical verbs in the same corpus, scored by the same
   rules (Welch's t-test, Cohen's d, Holm correction).

Only the sentiment of the effect is analysed.

## Data

Corpus text is **not** included: COCA, the BNC, enTenTen21 and Reddit text cannot be redistributed. To re-run the
analysis, obtain the samples and place them under `data/raw/`:

| Corpus | Source | Sample per expression | Where it goes |
|---|---|---|---|
| enTenTen21 | Sketch Engine, `preloaded/ententen21_tt31` | 10,000 random concordance lines | `data/raw/sketchengine/` |
| BNC | Sketch Engine, `preloaded/bnc2_tt31` | 10,000 random lines, or all hits if fewer | `data/raw/sketchengine/` |
| COCA | english-corpora.org (List search, "ALL FORMS (SAMPLE): 500") | 500 random lines (the site's maximum) | `data/raw/coca/` |
| AskReddit | Pushshift / Arctic Shift dump `RC_2018-01.zst` (e.g. via Academic Torrents) | every January 2018 sentence containing a studied expression | `data/raw/reddit/` |

- [`docs/queries.tsv`](docs/queries.tsv) lists every query used, with the corpus, the number of hits and the sample size.
- [`docs/concordance_format.md`](docs/concordance_format.md) describes the file format the scripts expect.
- Baselines: 10,000 random lexical-verb lines from each of enTenTen21 and BNC (`[tag="VV.*"]`); a random
  3-million-word subsample of AskReddit's first 10 million words of January 2018; for COCA, which offers no random
  sample of all verbs, every lexical verb in 5,500 random lines around 11 frequent function words.

Lexicons go in `lexicons/` (see [`lexicons/README.md`](lexicons/README.md)): the Hedonometer word list
(labMT-en-v2) and, for one robustness check, the Warriner et al. (2013) valence norms.

## Installation

Python 3.11 (spaCy 3.6.0 supports Python up to 3.11). The parser version matters: the results were produced with
spaCy 3.6.0 and the model `en_core_web_sm` 3.6.0, the version Glass used.

```bash
git clone <this repository> && cd <repository>
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.6.0/en_core_web_sm-3.6.0-py3-none-any.whl
pip install -e .
python -m nltk.downloader punkt_tab wordnet        # sentence splitting and lemmatising for the Reddit steps
```

All paths are set in [`causesent/config.py`](causesent/config.py). By default data live in `data/` inside the
repository; set `CAUSESENT_DATA` to use another folder.

## Running the analysis

[`run_pipeline.sh`](run_pipeline.sh) runs every step in order; each step skips work already done. The steps:

| Step | Script | What it does |
|---|---|---|
| 1 | `pipeline/01_reddit_extract_askreddit.py` | extract the r/AskReddit comments from the monthly dump |
| 2 | `pipeline/02_reddit_sentences.py` | Glass's comment filters and sentence splitting; keep sentences with a studied expression (and, separately, all sentences of the first 10 million words, for the baseline) |
| 3 | `pipeline/03_reddit_score.py` | parse the Reddit sentences, find and score every studied expression |
| 4 | `pipeline/04_reddit_baseline.py` | Reddit baseline: all other verbs in a 3-million-word sample |
| 5 | `pipeline/05_coca_prepare.py` | convert COCA's paragraph marks and copyright gaps into sentence boundaries |
| 6 | `pipeline/06_score_concordances.py` | score the enTenTen21 / BNC (`--source sketchengine`) or COCA (`--source coca`) samples |
| 7 | `pipeline/07_sketchengine_baseline.py` | enTenTen21 and BNC baselines |
| 8 | `pipeline/08_coca_baseline.py` | COCA baseline |
| 9 | `pipeline/09_statistics.py` | every expression against its corpus's baseline, for 4 scoring variants × 3 measures; summary tables by expression and by frame |
| 10 | `pipeline/10_extra_statistics.py` | further analyses: distributions, ranks among other verbs, frame-adjusted means, frame-by-frame comparisons, word groups |
| 11 | `pipeline/11_make_get_followup.py` | the *make* / *get* follow-up: their two-object lines added back (version C) and compared with the headline (version B) |
| – | `figures/*.py` | figures (main figure: `fig_effect_sentiment.py`) |

Parsing is the slow part: the Reddit steps parse about 2 million sentences, the concordance steps about 1.7 million
lines. Everything after step 8 runs in minutes.

## Scoring rules

The full rules, with examples, are in [`docs/scoring_rules.md`](docs/scoring_rules.md). In short:

- **Effect after the expression.** No complement: the object's head noun (*cause an accident* → *accident*).
  Object plus complement: the head noun **N** and the complement's verb or adjective **V** (*force the victims to
  flee* → *victim* + *flee*; *made the crowd happy* → *crowd* + *happy*; pronouns are not scored, so *made him happy* →
  *happy*). That-clauses: the clause's subject and its verb or predicate (*ensure that the road is safe* → *road* +
  *safe*).
- **Effect before the expression** (*result from*, *stem from*, *because of*, *due to* …): its head noun, or the
  subject and verb of the clause (*the game was cancelled because of rain* → *game* + *cancel*).
- **Correlation** (*associated with*, *correlated with*): both sides are scored.
- **Scores.** Each word is looked up in the Hedonometer as it occurs, or by its lemma when the form is not listed. A line scores the mean of N and V (or whichever is
  rated); without a complement, the head noun. An expression's mean pools all its lines and is reported only with at
  least 30 scored lines per corpus.
- **Which lines count.** Passives and negated effects (*persuaded him not to go*) are reported separately; negation
  of the causal word itself (*didn't persuade him*, *nothing caused*) is kept, as in Glass (2023), and every result is
  given for the positive forms, the negative forms and both combined (the headline). *make* and *get* count only in
  their causative frames (their two-object lines are left out). Colloquial *'cause* = *because* is left out
  of *cause*.
- **Robustness.** Four scoring variants: raw (main); neutral words (4–6) removed; adjectives and noun compounds
  averaged into the noun; the Warriner et al. (2013) valence norms instead of the Hedonometer.
- **Rule switches.** Five refinements agreed in October 2026 are on by default: (1) scoring the second noun of a
  double object for every verb (*caused me concerns* → *concern*); (2) doing the same when spaCy misreads the second
  noun as a bare verb (*causing people pain* → *pain*); (3) looking through quantity words (*a lot of questions* →
  *question*); (4) not scoring pronouns; and (5) leaving colloquial *'cause* = *because* out of *cause*. Each can be switched off, and `CAUSESENT_RULES=main` with
  `CAUSESENT_LABMT=labMT2english.txt` reproduces the first results; see
  [`docs/scoring_rules.md`](docs/scoring_rules.md#8-rule-switches-october-2026).

## The Glass replication

[`glass_replication/`](glass_replication/) re-runs Glass's own code (from her OSF project, <https://osf.io/mv5gk/>),
first on her first 10 million words of r/AskReddit, January 2018 (99.5% of her rows reproduced; *cause*
direct-object mean 3.97 against her 3.96), then on the whole month (4.5 million comments, 139 million words). See its
[README](glass_replication/README.md).

## Repository layout

```
causesent/              the library
  config.py             paths and rule switches
  targets.py            the studied expressions (the paper's 101, plus determine), their kinds, word groups, and the Reddit pre-filter
  senses.py             sense rules for so, since, as, for, therefore, thus, hence, consequently (2 Nov 2026)
  frames.py             finding the effect and tagging the frame (the rules)
  because_filter.py     telling colloquial 'cause = because from the verb
  scoring.py            scoring variants, which lines count, loading the scored lines
  stats.py              Welch's t-test, Cohen's d, Holm correction
pipeline/               steps 1-11, run in order
figures/                figures from the results
glass_replication/      re-running Glass's (2023) own code on AskReddit
spot_check/             a manual check of 800 random scored COCA lines (10 per expression)
docs/                   scoring rules, the corpus queries, the concordance file format
lexicons/               (download) the Hedonometer and Warriner lexicons
data/                   (created by the pipeline; not in the repository) raw samples, scored lines, results, figures
followups/              analyses outside the main pipeline: COCA by genre, Glass's own methods (see their READMEs)
released/               the main results table of the paper's run (pvalues_all.tsv.gz)
run_pipeline.sh         the whole analysis in order
```

## Outputs

| File (under `data/`) | Contents |
|---|---|
| `results/pvalues_all.tsv` | the main results: for each scoring × corpus × measure × expression, n, mean, baseline, difference with 95% CI, p, Cohen's d, Holm-corrected p |
| `results/tables/<scoring>_<corpus>_aggregate.tsv` | per expression: lines, mean, % of effects below 5, passive and negated groups |
| `results/tables/<scoring>_<corpus>_by_frame.tsv` | per expression and frame: lines and means of N, V and the line score |
| `results/extra/*.tsv` | the further analyses of steps 10 and 11 |
| `results/lines_<scoring>.pkl` | every line in the results with its scored words and scores (no corpus text) |
| `work/*_scored/` | every analysed line: frame, scored lemmas and word forms, scores, and the first 300 characters of the sentence (corpus text: do not redistribute) |
| `figures/` | figures |

## Reproducibility notes

- spaCy's analyses depend on the model version: use exactly `en_core_web_sm` 3.6.0.
- The paper's results come from one full run of this pipeline (3 November 2026; `released/results/pvalues_all.tsv.gz`).
  The only later change to the pipeline adds the expression *determine* (causal sense) as a separate add-on; it stays
  in the baselines, and with it added every result for the other 101 expressions is unchanged.

## References

Dodds, Peter Sheridan, Kameron Decker Harris, Isabel M. Kloumann, Catherine A. Bliss & Christopher M. Danforth. 2011.
Temporal patterns of happiness and information in a global social network: Hedonometrics and Twitter. *PLoS ONE*
6(12). e26752. <https://doi.org/10.1371/journal.pone.0026752>

Dodds, Peter Sheridan et al. 2015. Human language reveals a universal positivity bias. *Proceedings of the National
Academy of Sciences* 112(8). 2389–2394. <https://doi.org/10.1073/pnas.1411678112>

Glass, Lelia. 2023. Using the Anna Karenina principle to explain why *cause* favors negative-sentiment complements.
*Semantics and Pragmatics* 16(6). 1–48. <https://doi.org/10.3765/sp.16.6>

Honnibal, Matthew, Ines Montani, Sofie Van Landeghem & Adriane Boyd. 2020. spaCy: Industrial-strength natural
language processing in Python. <https://doi.org/10.5281/zenodo.1212303>

Reagan, Andrew J., Brian Tivnan, Jake Ryland Williams, Christopher M. Danforth & Peter Sheridan Dodds. 2017.
Sentiment analysis methods for understanding large-scale texts: a case for using continuum-scored words and word
shift graphs. *EPJ Data Science* 6(28). <https://doi.org/10.1140/epjds/s13688-017-0121-9>

Warriner, Amy Beth, Victor Kuperman & Marc Brysbaert. 2013. Norms of valence, arousal, and dominance for 13,915
English lemmas. *Behavior Research Methods* 45(4). 1191–1207. <https://doi.org/10.3758/s13428-012-0314-x>

## Licence

MIT; see [`LICENSE`](LICENSE).
