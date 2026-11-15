"""Calibrate the keyboard's step-size bands from data: how similar are real associations in the shipped vector space?

Relational mode maps the interval between two key presses to a band of similarity to the last word (small step =
close association, leap = distant one). This measures, in the bundle's word vectors (ConceptNet Numberbatch), the
similarity of direct associations (LWOW), two-step associations, random pairs, and each word's k-th nearest
neighbour, so band edges follow the data rather than guesses.

Usage: python tools/calibrate_bands.py . export/pt1-v5
Result used in the app (semantic-keyboard/src/engine/brain.ts BANDS): synonym zone > 0.55 (90th percentile of direct
associations, excluded), close 0.30-0.55, medium 0.18-0.30, far 0.08-0.18 (two-step associations, above random).
"""
import json, sys
import numpy as np

root, bundle = sys.argv[1], sys.argv[2]
meta = json.load(open(f"{root}/{bundle}/word_vectors.json")); words = meta["words"]
V = np.fromfile(f"{root}/{bundle}/word_vectors.bin", dtype=np.float16).astype(np.float32).reshape(len(words), meta["dim"])
pos = {w: i for i, w in enumerate(words)}
vocab = [v["word"] for v in json.load(open(f"{root}/data/vocab.json"))]
near, far = [], []
for f in ("assoc_train.npz", "assoc_val.npz"):
    d = np.load(f"{root}/data/{f}")
    for k in range(len(d["offsets"]) - 1):
        s = slice(d["offsets"][k], d["offsets"][k + 1])
        c = vocab[int(d["cue"][d["offsets"][k]])]
        if c not in pos:
            continue
        for j, tn, tf in zip(d["cand"][s], d["t_near"][s], d["t_far"][s]):
            w = vocab[j]
            if w in pos and w != c and (tn > 0 or tf > 0):
                (near if tn > 0 else far).append((pos[c], pos[w]))

sims = lambda pairs: np.array([V[a] @ V[b] for a, b in pairs])
rng = np.random.default_rng(0)
pairs = rng.integers(0, len(words), (20000, 2))
q = lambda x: " ".join(f"{p}%:{np.percentile(x, p):.2f}" for p in (10, 25, 50, 75, 90))
print(f"direct associations ({len(near)} pairs): {q(sims(near))}")
print(f"two-step associations ({len(far)} pairs): {q(sims(far))}")
print(f"random pairs: {q(np.einsum('ij,ij->i', V[pairs[:, 0]], V[pairs[:, 1]]))}")
S = -np.sort(-(V[rng.choice(len(words), 2000, replace=False)] @ V.T), axis=1)
for r in (1, 2, 5, 10, 32, 100):
    print(f"{r}-th nearest neighbour: median similarity {np.median(S[:, r]):.2f}")
