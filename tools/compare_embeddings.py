"""Which word embedding gives the app the best next-word candidates?

The app offers the model the last word's k nearest neighbours from the playable pool; the model can only pick
from those. For each held-out association cue (never trained on), this counts how many words the LLM free-association data (LWOW)
links to it land among its k neighbours, per embedding. Reads the gensim-data downloads directly
(.gz vector files only).

Usage: python tools/compare_embeddings.py . [--k 29] [--gensim-data ~/gensim-data]
"""
import argparse, gzip, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--k", type=int, default=29)
ap.add_argument("--gensim-data", default=os.path.expanduser("~/gensim-data"))
a = ap.parse_args()

vocab = [v["word"] for v in json.load(open(os.path.join(a.root, "data", "vocab.json")))]
pool = [l.strip() for l in open(os.path.join(a.root, "data", "playable.txt"))]
val = np.load(os.path.join(a.root, "data", "assoc_val.npz"))
near = {}
for k in range(len(val["offsets"]) - 1):
    s = slice(val["offsets"][k], val["offsets"][k + 1])
    tn, cand = val["t_near"][s], val["cand"][s]
    near[vocab[int(val["cue"][val["offsets"][k]])]] = {vocab[j] for j, t in zip(cand, tn) if t > 0}
need = set(pool) | set(near)


def read_text(path, key=lambda w: w):
    """word2vec text format (header line, then 'word v1 v2 ...'), keeping only words we need."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        next(f)
        for line in f:
            w, rest = line.split(" ", 1)
            w = key(w)
            if w in need and w not in out:
                out[w] = np.asarray(rest.split(), dtype=np.float32)
    return out


def read_w2v_binary(path, limit=1_000_000):
    from gensim.models import KeyedVectors
    kv = KeyedVectors.load_word2vec_format(path, binary=True, limit=limit)
    return {w: kv[w] for w in need if w in kv.key_to_index}


g = a.gensim_data
sources = {
    "GloVe 100 (current)": lambda: read_text(f"{g}/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"),
    "GloVe 300": lambda: read_text(f"{g}/glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz"),
    "fastText 300": lambda: read_text(f"{g}/fasttext-wiki-news-subwords-300/fasttext-wiki-news-subwords-300.gz"),
    "word2vec 300": lambda: read_w2v_binary(f"{g}/word2vec-google-news-300/word2vec-google-news-300.gz"),
    "Numberbatch 300": lambda: read_text(f"{g}/conceptnet-numberbatch-17-06-300/conceptnet-numberbatch-17-06-300.gz",
                                         key=lambda w: w[6:] if w.startswith("/c/en/") else None),
}
print(f"pool {len(pool)} playable words; held-out cues with associates: {sum(1 for c in near if near[c])}; k={a.k}")
for name, load in sources.items():
    vec = load()
    pw = [w for w in pool if w in vec]
    P = np.stack([vec[w] for w in pw]); P /= np.linalg.norm(P, axis=1, keepdims=True)
    hits, any_hit, n = [], [], 0
    for c, assoc in near.items():
        good = assoc & set(pw)
        if c not in vec or len(good) < 1:
            continue
        q = vec[c] / np.linalg.norm(vec[c])
        top = [pw[j] for j in np.argsort(-(P @ q))[:a.k + 1] if pw[j] != c][:a.k]
        h = len(good & set(top))
        hits.append(h / min(len(good), a.k)); any_hit.append(h > 0); n += 1
    print(f"  {name:20s} covers {len(pw)}/{len(pool)} pool words | cues {n} | associates found in top {a.k}: "
          f"{np.mean(hits):.1%} | cues with at least one: {np.mean(any_hit):.1%}", flush=True)
    del vec, P
