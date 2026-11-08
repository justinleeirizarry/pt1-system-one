"""
PT-1 word keyboard -- data preparation.

Builds everything the model trains on:
  vocab.json        words with part of speech and frequency
  embeddings.npy    GloVe-100 vectors for the vocab (public domain, safe to ship)
  props.npy/.mask   valence, arousal, dominance, concreteness in [-1, 1]
                    (TRAINING ONLY: Warriner is CC BY-NC-ND, don't ship these values)
  assoc_train.npz   per-cue candidate lists with soft targets:
  assoc_val.npz       t_near = direct association (small intervals)
                      t_far  = two-hop association (big leaps)
  stats.json, samples.txt   sanity checks

Usage:  python prepare_data.py [--vocab 8000] [--out data]
Needs:  pip install wordfreq numpy scipy ; git on PATH
"""
import argparse, csv, gzip, json, os, subprocess, urllib.request
import numpy as np
from scipy import sparse
from wordfreq import top_n_list, zipf_frequency

CACHE = "cache"
REPOS = {
    "LWOW": "https://github.com/LLMWorldOfWords/LWOW.git",                 # CC BY 4.0
    "concreteness": "https://github.com/ArtsEngine/concreteness.git",     # Brysbaert et al. 2014
    "XANEW": "https://github.com/JULIELab/XANEW.git",                      # Warriner et al. 2013, CC BY-NC-ND
}
GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
             "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz")
BADWORDS_URL = ("https://raw.githubusercontent.com/LDNOOBW/"
                "List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/en")
LWOW_FILES = ["FA_Haiku.csv", "FA_Mistral.csv"]   # add FA_Llama3.csv if you like
RESPONSE_WEIGHTS = (1.0, 0.8, 0.6)                 # first response = strongest association
EXTRA_BLOCK = {"nigger", "fag", "retard", "tranny", "spic", "kike", "chink"}  # belt and braces


# ---------------------------------------------------------------- fetching
def fetch():
    os.makedirs(CACHE, exist_ok=True)
    for name, url in REPOS.items():
        path = os.path.join(CACHE, name)
        if not os.path.exists(path):
            print(f"cloning {name} ...")
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, path], check=True)
    for url, fname in [(GLOVE_URL, "glove100.gz"), (BADWORDS_URL, "badwords.txt")]:
        path = os.path.join(CACHE, fname)
        if not os.path.exists(path):
            print(f"downloading {fname} ...")
            urllib.request.urlretrieve(url, path)


# ---------------------------------------------------------------- loading
def load_brysbaert():
    out = {}
    path = os.path.join(CACHE, "concreteness", "Concreteness_ratings_Brysbaert_et_al_BRM.txt")
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            w = row["Word"].strip().lower()
            if row["Bigram"].strip() != "0":
                continue
            out[w] = {"conc": float(row["Conc.M"]), "pos": row["Dom_Pos"].strip()}
    return out


def load_warriner():
    out = {}
    with open(os.path.join(CACHE, "XANEW", "Ratings_Warriner_et_al.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["Word"].strip().lower()] = (
                float(row["V.Mean.Sum"]), float(row["A.Mean.Sum"]), float(row["D.Mean.Sum"]))
    return out


def load_glove(keep):
    vecs = {}
    with gzip.open(os.path.join(CACHE, "glove100.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) == 2:              # word2vec header
                continue
            if parts[0] in keep:
                vecs[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    return vecs


def load_badwords():
    with open(os.path.join(CACHE, "badwords.txt"), encoding="utf-8") as f:
        words = {l.strip().lower() for l in f if l.strip()}
    return words | EXTRA_BLOCK


# ---------------------------------------------------------------- building
def build_vocab(n, brys, glove, bad):
    vocab = []
    for w in top_n_list("en", 100000):
        if len(vocab) >= n:
            break
        info = brys.get(w)
        if (info is None or not w.isalpha() or len(w) < 2 or w in bad
                or info["pos"] in ("Name", "#N/A", "") or w not in glove):
            continue
        vocab.append(w)
    return vocab


def build_props(vocab, brys, warr):
    props = np.zeros((len(vocab), 4), np.float32)   # valence, arousal, dominance, concreteness
    mask = np.zeros((len(vocab), 4), bool)
    for i, w in enumerate(vocab):
        if w in warr:
            v, a, d = warr[w]
            props[i, :3] = [(v - 5) / 4, (a - 5) / 4, (d - 5) / 4]   # 1..9 -> -1..1
            mask[i, :3] = True
        props[i, 3] = (brys[w]["conc"] - 3) / 2                        # 1..5 -> -1..1
        mask[i, 3] = True
    return props, mask


def build_assoc(vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    rows, cols, vals = [], [], []
    for fname in LWOW_FILES:
        path = os.path.join(CACHE, "LWOW", "LWOW_datasets", "processed_datasets", fname)
        with open(path, encoding="utf-8") as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                c = idx.get(row[0].strip().lower())
                if c is None:
                    continue
                for resp, wt in zip(row[1:4], RESPONSE_WEIGHTS):
                    j = idx.get(resp.strip().lower())
                    if j is not None and j != c:
                        rows.append(c); cols.append(j); vals.append(wt)
    n = len(vocab)
    C = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    C.sum_duplicates()
    rs = np.asarray(C.sum(1)).ravel()
    A1 = sparse.diags(np.divide(1, rs, out=np.zeros_like(rs), where=rs > 0)) @ C

    # two-hop: things one step removed, excluding direct associates and self
    A2 = (A1 @ A1).tolil()
    A2.setdiag(0)
    A2 = A2.tocsr()
    A2 = A2 - A2.multiply(A1 > 0)
    A2.eliminate_zeros()
    rs2 = np.asarray(A2.sum(1)).ravel()
    A2 = sparse.diags(np.divide(1, rs2, out=np.zeros_like(rs2), where=rs2 > 0)) @ A2
    return A1.tocsr(), A2.tocsr(), rs > 0


def top_k(row, k):
    if row.nnz == 0:
        return np.array([], int)
    order = np.argsort(-row.data)[:k]
    return row.indices[order]


def build_examples(cues, A1, A2, emb_norm, rng, k_near=40, k_far=40, k_hard=20, k_rand=40):
    """For each cue: a candidate list mixing near, far, hard and random negatives."""
    n = A1.shape[0]
    cue_ids, cand_ids, t_near, t_far, offsets = [], [], [], [], [0]
    for c in cues:
        near = top_k(A1[c], k_near)
        far = top_k(A2[c], k_far)
        known = set(near) | set(far) | {c}
        # hard negatives: embedding-similar but ranked 50-300, not in association data
        sims = emb_norm @ emb_norm[c]
        ranked = np.argsort(-sims)[50:300]
        hard = [j for j in ranked if j not in known]
        hard = rng.choice(hard, size=min(k_hard, len(hard)), replace=False) if hard else []
        rand = [j for j in rng.choice(n, size=k_rand * 2, replace=False) if j not in known][:k_rand]
        cands = np.unique(np.concatenate([near, far, np.asarray(hard, int), np.asarray(rand, int)]))
        tn = np.asarray(A1[c, cands].todense()).ravel()
        tf = np.asarray(A2[c, cands].todense()).ravel()
        cue_ids.append(np.full(len(cands), c)); cand_ids.append(cands)
        t_near.append(tn / tn.sum() if tn.sum() > 0 else tn)
        t_far.append(tf / tf.sum() if tf.sum() > 0 else tf)
        offsets.append(offsets[-1] + len(cands))
    cat = lambda xs, dt: np.concatenate(xs).astype(dt)
    return dict(cue=cat(cue_ids, np.int32), cand=cat(cand_ids, np.int32),
                t_near=cat(t_near, np.float32), t_far=cat(t_far, np.float32),
                offsets=np.asarray(offsets, np.int64))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    fetch()
    brys, warr, bad = load_brysbaert(), load_warriner(), load_badwords()
    glove = load_glove(set(brys))
    vocab = build_vocab(args.vocab, brys, glove, bad)
    print(f"vocab: {len(vocab)} words")

    emb = np.stack([glove[w] for w in vocab])
    emb_norm = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    props, mask = build_props(vocab, brys, warr)
    A1, A2, has_assoc = build_assoc(vocab)

    cues = np.flatnonzero(has_assoc)
    rng.shuffle(cues)
    n_val = int(len(cues) * args.val)
    val_cues, train_cues = np.sort(cues[:n_val]), np.sort(cues[n_val:])
    train = build_examples(train_cues, A1, A2, emb_norm, rng)
    val = build_examples(val_cues, A1, A2, emb_norm, rng)

    # save
    with open(os.path.join(args.out, "vocab.json"), "w") as f:
        json.dump([{"word": w, "pos": brys[w]["pos"], "zipf": zipf_frequency(w, "en")}
                   for w in vocab], f)
    np.save(os.path.join(args.out, "embeddings.npy"), emb.astype(np.float16))
    np.save(os.path.join(args.out, "props.npy"), props)
    np.save(os.path.join(args.out, "props_mask.npy"), mask)
    np.savez_compressed(os.path.join(args.out, "assoc_train.npz"), **train)
    np.savez_compressed(os.path.join(args.out, "assoc_val.npz"), **val)

    stats = {
        "vocab": len(vocab),
        "cues_with_associations": int(has_assoc.sum()),
        "train_cues": len(train_cues), "val_cues": len(val_cues),
        "train_pairs": int(len(train["cand"])), "val_pairs": int(len(val["cand"])),
        "direct_links": int(A1.nnz), "two_hop_links": int(A2.nnz),
        "coverage": {name: float(mask[:, i].mean())
                     for i, name in enumerate(["valence", "arousal", "dominance", "concreteness"])},
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # human-readable sanity check
    idx = {w: i for i, w in enumerate(vocab)}
    lines = []
    for w in ["ocean", "happy", "music", "winter", "fire", "dream", "bread", "silence"]:
        if w not in idx or not has_assoc[idx[w]]:
            continue
        i = idx[w]
        near = [vocab[j] for j in top_k(A1[i], 8)]
        far = [vocab[j] for j in top_k(A2[i], 8)]
        v = f"{props[i,0]:+.2f}" if mask[i, 0] else "  n/a"
        lines.append(f"{w:8s} valence {v} conc {props[i,3]:+.2f}\n"
                     f"   near: {', '.join(near)}\n   far:  {', '.join(far)}")
    with open(os.path.join(args.out, "samples.txt"), "w") as f:
        f.write("\n\n".join(lines) + "\n")
    print(json.dumps(stats, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
