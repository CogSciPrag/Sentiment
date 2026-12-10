"""Month sentences (step-2 output: Glass's comment loop and sentence splitting) containing a form of a method-1 verb,
in priority order: A = some verb other than get/make; B = make (no other verb than get); C = get only."""
import gzip, glob, re, sys, os
sys.path.insert(0, "code"); from count_forms import F
DATA = os.environ.get("GM_DATA", "data") + "/"   # inputs and outputs that contain corpus text (see README)
RX = re.compile(r"\b(" + "|".join(sorted(F, key=len, reverse=True)) + r")\b", re.I)
A, B, Cc = [], [], []
for fn in sorted(glob.glob(DATA + "reddit_sentences_month/sentences/*.gz")):
    for raw in gzip.open(fn, "rb"):
        s = raw.decode("utf-8")[:-1].split("\t", 2)[2]
        hit = {F[m.lower()] for m in RX.findall(s)}
        if not hit: continue
        assert "\n" not in s
        (A if hit - {"get", "make"} else B if "make" in hit else Cc).append(s)
for name, L in (("A", A), ("B", B), ("C", Cc)):
    open(DATA + f"sents_{name}.txt", "w", encoding="utf-8", newline="\n").write("".join(x + "\n" for x in L)); print(name, len(L))
