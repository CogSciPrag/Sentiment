"""Number of >=5-word sentences in her first 10 million words (her loop stops once wordcount > 10,000,000)."""
import gzip, hashlib, json, string, sys
from nltk.tokenize import sent_tokenize
h64 = lambda s: int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")
seen = set(); wc = 0; n = 0; TR = str.maketrans('', '', string.punctuation); comments = 0
for line in gzip.open(sys.argv[1], "rt"):
    if not line.strip(): continue
    d = json.loads(line)
    if wc > 10_000_000: break
    if d["subreddit"].lower() == "askreddit" and wc < 10_000_000:
        b = d["body"].replace("&gt;", "").replace("\"", "").replace("*", "").replace("\\", "")
        if (" bot " not in b) and ("[deleted]" not in b) and ("[removed]" not in b) and ("contact the moderators of this subreddit" not in b):
            h = h64(b)
            if h in seen: continue
            seen.add(h); wc += len(b.split(" ")); comments += 1
            for s in sent_tokenize(b.replace("\t", " ").replace("\n", " ").replace(".", ". ")):
                if len(s.translate(TR).split(" ")) >= 5: n += 1
print(json.dumps(dict(comments=comments, words=wc, sentences_ge5=n)))
