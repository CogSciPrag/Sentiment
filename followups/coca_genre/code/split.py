import numpy as np, pandas as pd
from causesent import scoring as SL
T0 = pd.read_pickle("T0_coca.pkl").reset_index(drop=True); B0 = pd.read_pickle("B0_coca.pkl").reset_index(drop=True)
T0["rid"] = np.arange(len(T0)); B0["rid"] = np.arange(len(B0))
T = SL.prep(SL.rescore(T0, "raw")); B = SL.prep(SL.rescore(B0, "raw"), baseline=True)
for D, D0 in ((T, T0), (B, B0)):
    if "reference" not in D: D["reference"] = D.rid.map(D0.set_index("rid").reference)
    D["genre"] = D.reference.str.split().str[1]
T = T[T.agg_score.notna()]; B = B[(B.item == SL.BASELINE) & B.agg_score.notna()]
print("check: cause n", (T.item == "cause").sum(), "mean %.4f" % T[T.item == "cause"].agg_score.mean(),
      "| baseline n", len(B), "mean %.4f" % B.agg_score.mean())
T[["item", "genre", "reference", "frame", "polarity", "agg_score", "score_N", "score_V"]].to_csv("coca_items_genre.tsv", sep="\t", index=False)
B[["item", "genre", "reference", "frame", "polarity", "agg_score", "score_N", "score_V"]].to_csv("coca_baseline_genre.tsv", sep="\t", index=False)
print(B.genre.value_counts())
