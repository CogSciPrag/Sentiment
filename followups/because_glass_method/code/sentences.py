"""Her cell-59 comment loop (via the replication's copy), over the whole month (the four parts, in dump order),
no word budget. Writes the sentences her code passes to get_sconj (>= 5 words after removing punctuation).
Duplicate comments are detected with a 64-bit hash of the body (as in pipeline step 2) instead of the full text."""
import gzip, hashlib, json, string, sys
from nltk.tokenize import sent_tokenize
inputs = sys.argv[1:-1]; out = sys.argv[-1]
def get_reader(fn):
    for line in gzip.open(fn, "rt"):
        if line.strip(): yield json.loads(line)
h64 = lambda s: int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")
seen = set(); counter = wordcount = nsent = nkept = 0
TR = str.maketrans('', '', string.punctuation)
with gzip.open(out, "wb", compresslevel=3) as fo:
    for fn in inputs:
        for d in get_reader(fn):
            sub = d["subreddit"].lower()
            if sub == "askreddit":
                d["body"] = d["body"].replace("&gt;", "").replace("\"", "").replace("*", "").replace("\\", "")
                if (not " bot " in d["body"]) and (not "[deleted]" in d["body"]) and (not "[removed]" in d["body"]) and \
                   (not ("contact the moderators of this subreddit" in d["body"])):
                    hb = h64(d["body"])
                    if hb in seen: continue
                    seen.add(hb)
                    wordcount += len(d["body"].split(" ")); counter += 1
                    for sent in sent_tokenize(d["body"].replace("\t", " ").replace("\n", " ").replace(".", ". ")):
                        nsent += 1
                        if len(sent.translate(TR).split(" ")) >= 5:
                            fo.write(sent.replace("\n", " ").encode("utf-8", "surrogatepass") + b"\n"); nkept += 1
                    if counter % 500000 == 0: print(f"{counter:,} comments, {wordcount:,} words, {nkept:,}/{nsent:,} sentences", flush=True)
print(json.dumps(dict(comments=counter, words=wordcount, sentences=nsent, sentences_ge5=nkept)), flush=True)
