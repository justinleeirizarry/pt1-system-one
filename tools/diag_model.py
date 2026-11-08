"""Model diagnostics: what is the trained model actually answering?
Usage: python tools/diag_model.py . runs/<name> [questions_folder]"""
import json, os, sys
from collections import Counter
import numpy as np
import torch, torch.nn.functional as F

root, run = sys.argv[1], sys.argv[2]
QDIR = sys.argv[3] if len(sys.argv) > 3 else "questions"
sys.path.insert(0, root)
from train import WordTokenizer, TinyEncoder, HFTokenizer, HFEncoder, SystemOne, collect

D = os.path.join(root, "data")
vocab = json.load(open(os.path.join(D, "vocab.json")))
idx = {v["word"]: i for i, v in enumerate(vocab)}
props = np.load(os.path.join(D, "props.npy"))
load = lambda s: [json.loads(l) for l in open(os.path.join(D, QDIR, f"{s}.jsonl"))]

ck = torch.load(os.path.join(root, run, "model.pt"), map_location="cpu")
if ck["encoder"] == "tiny":
    tok = WordTokenizer(ck["tok_itos"])
    glove = np.load(os.path.join(D, "embeddings.npy")).astype(np.float32)
    model = SystemOne(TinyEncoder(tok, [v["word"] for v in vocab], glove))
else:
    tok, model = HFTokenizer(ck["encoder"]), SystemOne(HFEncoder(ck["encoder"]))
model.load_state_dict(ck["model"]); model.eval()
temps = ck["temps"]

def preds(qs):
    lg = collect(model, tok, qs, "cpu")
    P = [F.softmax(l / temps[q["type"]], -1).numpy() for l, q in zip(lg, qs)]
    return [int(p.argmax()) for p in P], [float(p.max()) for p in P]

to_level = lambda x: int(np.clip(np.floor((x + 1) / 2 * 5), 0, 4))

# ---- val_family: which dimension is the model really comparing on?
qs = load("val_family")
pr, conf = preds(qs)
ids = [[idx[o] for o in q["options"]] for q in qs]
print("== val_family compare_arousal")
print(f"  model acc {np.mean([p == q['answer'] for p, q in zip(pr, qs)]):.3f}, mean confidence {np.mean(conf):.3f}")
for name, f in [("highest valence", lambda i: props[i, 0]), ("largest |valence|", lambda i: np.abs(props[i, 0])),
                ("highest arousal", lambda i: props[i, 1]), ("highest concreteness", lambda i: props[i, 3])]:
    agree = np.mean([p == int(np.argmax(f(i))) for p, i in zip(pr, ids)])
    print(f"  model pick == {name}: {agree:.3f}")
by_tpl = Counter(); hit = Counter()
for p, q, i in zip(pr, qs, ids):
    by_tpl[q["question"]] += 1; hit[q["question"]] += p == int(np.argmax(props[i, 0]))
for t in by_tpl:
    print(f"    '{t}': agrees with highest valence {hit[t]/by_tpl[t]:.2f}")

# ---- score_arousal: seen vs held-out wording
print("\n== score_arousal predictions vs each dimension's true level")
for split in ["val_words", "val_templates"]:
    qs = [q for q in load(split) if q["family"] == "score_arousal"]
    pr, conf = preds(qs)
    w = [idx[q["state"].split(": ")[1]] for q in qs]
    row = {n: np.mean([p == to_level(props[i, d]) for p, i in zip(pr, w)])
           for n, d in [("arousal", 1), ("valence", 0), ("concreteness", 3)]}
    print(f"  {split}: acc {row['arousal']:.3f} | matches valence level {row['valence']:.3f}"
          f" | matches concreteness level {row['concreteness']:.3f} | conf {np.mean(conf):.2f}")
    print(f"    predicted levels {sorted(Counter(pr).items())}  true {sorted(Counter(q['answer'] for q in qs).items())}")
