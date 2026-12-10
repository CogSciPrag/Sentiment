# Follow-up analyses

Three analyses reported in the paper that sit outside the main pipeline. Each folder has its code (`code/`), its
text-free results (`results/`) and a README saying how the results were produced and how to re-run them.

| Folder | In the paper | Re-runnable from this repository alone? |
|---|---|---|
| [`coca_genre/`](coca_genre/) | Figure 2 (*cause* by COCA genre) and its statistics | Yes: the per-line scores are included |
| [`glass_method/`](glass_method/) | Section 3.1.3 and Figure 9 (Glass's own method on the 20 expressions) | The final step needs Glass's verb rows for the month, which contain Reddit text; the tables it produces are included |
| [`because_glass_method/`](because_glass_method/) | The *because* result in the footnote to Section 3.1.3 | Needs the Reddit month; the tables it produces are included |

Inputs that contain corpus text are never part of the repository. Scripts that need them read them from a `data/`
folder (or the folder named in the README), which is ignored by git.
