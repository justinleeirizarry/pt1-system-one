"""App-realistic next-word test: pick the next word from a realistic candidate set, given the chain so far.

Candidates: the last word's 29 nearest neighbours in GloVe space -- the way a fresh app would gather
options for 29 keys -- so every option is related and the model must rank, not just reject nonsense.

The chain is (a -> b): b is a held-out association cue (never trained on), a its strongest associate. A pick is
good if the LLM free-association data (LWOW) links it to b. Random picking is the baseline.

Usage: python tools/eval_app.py . runs/minilm_v4_s0 [runs/...] [--k 29]
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_run

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("runs", nargs="+")
ap.add_argument("--k", type=int, default=29, help="candidates per question (default 29, one per key)")
ap.add_argument("--pool", default="data/playable.txt", help="candidate words (default: whole vocab if missing)")
ap.add_argument("--max-questions", type=int, default=400)
a = ap.parse_args()
sys.path.insert(0, a.root)
from train import collect

vocab = [v["word"] for v in json.load(open(os.path.join(a.root, "data", "vocab.json")))]
idx = {w: i for i, w in enumerate(vocab)}
val = np.load(os.path.join(a.root, "data", "assoc_val.npz"))   # held-out cues only
near = {}
for k in range(len(val["offsets"]) - 1):
    s = slice(val["offsets"][k], val["offsets"][k + 1])
    c = int(val["cue"][val["offsets"][k]])
    tn, cand = val["t_near"][s], val["cand"][s]
    near[vocab[c]] = [vocab[j] for j in cand[np.argsort(-tn)] if tn[cand.tolist().index(j)] > 0] if tn.sum() else []

emb = np.load(os.path.join(a.root, "data", "embeddings.npy")).astype(np.float32)
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
pool = {l.strip() for l in open(os.path.join(a.root, a.pool))} if os.path.exists(os.path.join(a.root, a.pool)) else set(vocab)
in_pool = np.array([w in pool for w in vocab])
print(f"candidate pool: {in_pool.sum()} words")
qs, rng = [], np.random.default_rng(0)
for b, assoc in near.items():
    if len(assoc) < 2:
        continue
    # candidates: neighbours of b, minus b itself and the previous word
    prev = assoc[0]
    sims = emb @ emb[idx[b]]
    cands = [vocab[j] for j in np.argsort(-sims) if in_pool[j] and vocab[j] not in (b, prev)][:a.k]
    good = [w for w in cands if w in set(assoc[1:])]
    if len(good) >= 1 and len(cands) - len(good) >= 10:
        qs.append({"type": "choice", "family": "app_next_word", "seed": "neighbours", "state": f"Chain: {prev} -> {b}",
                   "question": "Which word should the next key play?", "options": cands, "good": good})
rng.shuffle(qs)
qs = qs[:a.max_questions]
base = np.mean([len(q["good"]) / len(q["options"]) for q in qs])
print(f"{len(qs)} questions, {np.mean([len(q['options']) for q in qs]):.0f} options each; "
      f"random pick is good {base:.1%} of the time")

device = "mps" if torch.backends.mps.is_available() else "cpu"
for run in a.runs:
    model, tok, temps = load_run(a.root, run, device)
    hit1, hit3, conf_good, conf_bad = [], [], [], []
    for lg, q in zip(collect(model, tok, qs, device, bs=8), qs):
        p = F.softmax(lg / temps["choice"], -1).numpy()
        order = np.argsort(-p)
        top = q["options"][order[0]]
        hit1.append(top in q["good"]); hit3.append(any(q["options"][j] in q["good"] for j in order[:3]))
        (conf_good if top in q["good"] else conf_bad).append(p.max())
    print(f"== {run}: top pick good {np.mean(hit1):.1%} (x{np.mean(hit1)/base:.1f} random) | a good word in top 3 "
          f"{np.mean(hit3):.1%} | confidence when good {np.mean(conf_good):.2f}, when not {np.mean(conf_bad):.2f}")
