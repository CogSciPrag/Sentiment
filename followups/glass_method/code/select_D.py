"""Part D: month sentences with a multiword item (lead to, result in/from, contribute to, account for, succeed in, give rise to,
bring about, stem from, arise from, depend on) that are not already in parts A-C (no form of the 56 single verbs)."""
import gzip, glob, re, sys, os
sys.path.insert(0, "code"); from count_forms import F
DATA = os.environ.get("GM_DATA", "data") + "/"   # inputs and outputs that contain corpus text (see README)
RX = re.compile(r"\b(" + "|".join(sorted(F, key=len, reverse=True)) + r")\b", re.I)
MW = [r"\b(lead|leads|led|leading)\b.*\bto\b", r"\b(result|results|resulted|resulting)\b.*\b(in|from)\b",
      r"\b(contribute|contributes|contributed|contributing)\b.*\bto\b", r"\b(account|accounts|accounted|accounting)\b.*\bfor\b",
      r"\b(succeed|succeeds|succeeded|succeeding)\b.*\bin\b", r"\b(give|gives|gave|given|giving)\b.*\brise\b.*\bto\b",
      r"\b(bring|brings|brought|bringing)\b.*\babout\b", r"\b(stem|stems|stemmed|stemming)\b.*\bfrom\b",
      r"\b(arise|arises|arose|arisen|arising)\b.*\bfrom\b", r"\b(depend|depends|depended|depending)\b.*\bon\b"]
MX = re.compile("|".join("(?:%s)" % m for m in MW), re.I)
out = []
for fn in sorted(glob.glob(DATA + "reddit_sentences_month/sentences/*.gz")):
    for raw in gzip.open(fn, "rb"):
        s = raw.decode("utf-8")[:-1].split("\t", 2)[2]
        if MX.search(s) and not RX.search(s): out.append(s)
open(DATA + "sents_D.txt", "w", encoding="utf-8", newline="\n").write("".join(x + "\n" for x in out)); print("D", len(out))
