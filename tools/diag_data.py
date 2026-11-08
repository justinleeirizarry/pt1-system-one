"""Data-only diagnostics: odd_one_out shortcut and val_family vs valence.
Usage: python tools/diag_data.py . [questions_folder]"""
import json, os, sys
import numpy as np
import torch, torch.nn.functional as F

root = sys.argv[1]
QDIR = sys.argv[2] if len(sys.argv) > 2 else "questions"
D = os.path.join(root, "data")
vocab = json.load(open(os.path.join(D, "vocab.json")))
idx = {v["word"]: i for i, v in enumerate(vocab)}
zipf = np.array([v["zipf"] for v in vocab], np.float32)
emb = np.load(os.path.join(D, "embeddings.npy")).astype(np.float32)
embn = emb / np.linalg.norm(emb, axis=1, keepdims=True)
props = np.load(os.path.join(D, "props.npy")); mask = np.load(os.path.join(D, "props_mask.npy"))
load = lambda s: [json.loads(l) for l in open(os.path.join(D, QDIR, f"{s}.jsonl"))]
splits = {s: load(s) for s in ["train", "val_words", "val_templates", "val_family"]}

# ---------------- 1. odd_one_out: can a model that sees ONE word at a time solve it?
def ooo(s): return [q for q in splits[s] if q["family"] == "odd_one_out"]
def acc(qs, f): return np.mean([int(np.argmax(f(q))) == q["answer"] for q in qs])
ids = lambda q: [idx[o] for o in q["options"]]

print("== odd_one_out (5 options, chance 20%)")
for s in ["val_words", "val_templates"]:
    qs = ooo(s)
    print(f"  {s}: rarest word {acc(qs, lambda q: -zipf[ids(q)]):.3f} | "
          f"least similar to others (uses context) "
          f"{acc(qs, lambda q: -((embn[ids(q)] @ embn[ids(q)].T).sum(1))):.3f}")

# context-free learned scorer: logistic score per word from (GloVe, zipf), softmax over options
X = torch.tensor(np.concatenate([emb, zipf[:, None]], 1))
X = (X - X.mean(0)) / X.std(0)
w = torch.zeros(X.shape[1], requires_grad=True)
tr = ooo("train")
opt = torch.optim.Adam([w], lr=0.01)
for _ in range(300):
    lg = torch.stack([X[ids(q)] @ w for q in tr])
    loss = F.cross_entropy(lg, torch.tensor([q["answer"] for q in tr]))
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    for s in ["val_words", "val_templates"]:
        print(f"  {s}: context-free linear scorer {acc(ooo(s), lambda q: (X[ids(q)] @ w).numpy()):.3f}")

# ---------------- 2. val_family: is "most exciting" separable from "most positive"?
print("\n== val_family compare_arousal (4 options, chance 25%)")
m = mask[:, 0] & mask[:, 1]
print(f"  corr(valence, arousal) over vocab: {np.corrcoef(props[m, 0], props[m, 1])[0, 1]:+.3f}")
qs = splits["val_family"]
for name, d in [("highest valence", 0), ("highest arousal (truth)", 1), ("highest concreteness", 3)]:
    print(f"  pick {name}: {acc(qs, lambda q: props[ids(q), d]):.3f}")
print(f"  pick |valence| largest: {acc(qs, lambda q: np.abs(props[ids(q), 0])):.3f}")
