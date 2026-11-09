"""Follow-up to experiment_offsets.py: why don't word steps replay, and does a "pattern of moves" version work?

1. Ceiling: for a step a -> b replayed from c, the best alignment any playable word d achieves,
   max_d cos(v(d) - v(c), v(b) - v(a)) over words at a usable distance from c. If even this is low, the word pool
   can't express arbitrary arrows, whatever the picking rule.
2. Directions version: learn a few meaningful directions in the vector space from the Claude ratings (ridge
   regression of brightness, warmth, arousal, weight, valence on the vectors). Describe a step by how far it moves
   along each direction (a 5-number "move"); replay that move from c by picking, among c's neighbours at the same
   distance, the word whose move best matches (cosine in the 5-d move space), with the model breaking near-ties.
   Fidelity here = cosine between the original and replayed 5-d moves (random picks give ~0).

Usage: python tools/experiment_offsets2.py .
"""
import json, os, random, sys
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

root = sys.argv[1]; B = os.path.join(root, "export/pt1-v5")
rng = random.Random(1)
meta = json.load(open(f"{B}/word_vectors.json")); words = meta["words"]
V = np.fromfile(f"{B}/word_vectors.bin", dtype=np.float16).astype(np.float32).reshape(len(words), meta["dim"])
pos = {w: i for i, w in enumerate(words)}
R = json.load(open(f"{B}/word_ratings.json")); rd = R["dims"]
vocab = [v["word"] for v in json.load(open(f"{root}/data/vocab.json"))]
assoc = {}
for f in ("assoc_train.npz", "assoc_val.npz"):
    d = np.load(f"{root}/data/{f}")
    for k in range(len(d["offsets"]) - 1):
        s = slice(d["offsets"][k], d["offsets"][k + 1]); c = vocab[int(d["cue"][d["offsets"][k]])]
        assoc[c] = {vocab[j] for j, t in zip(d["cand"][s], d["t_near"][s]) if t > 0 and vocab[j] in pos}

# --- meaningful directions: ridge regression from vectors to ratings, one direction per quality
DIMS = ["brightness", "warmth", "arousal", "weight", "valence"]
Y = np.array([[R["words"][w][rd.index(q)] for q in DIMS] for w in words], dtype=np.float32)
Y = (Y - Y.mean(0)) / Y.std(0)
lam = 10.0
Wd = np.linalg.solve(V.T @ V + lam * np.eye(V.shape[1]), V.T @ Y)          # 300 x 5
pred = V @ Wd
print("how well the directions capture each quality (r, in-sample):",
      {q: round(float(np.corrcoef(pred[:, i], Y[:, i])[0, 1]), 2) for i, q in enumerate(DIMS)})
P = V @ Wd                                                                    # each word's position along the 5 directions

tok = Tokenizer.from_file(f"{B}/tokenizer.json"); tok.enable_padding(); tok.enable_truncation(64)
sess = ort.InferenceSession(f"{B}/model.int8.onnx", providers=["CPUExecutionProvider"])
temp = json.load(open(f"{B}/temps.json"))["temps"]["choice"]
def ask(c, opts):
    enc = tok.encode_batch([(f"Chain: {c} Which word should the next key play?", o) for o in opts])
    feeds = {n: np.array([getattr(e, at) for e in enc], dtype=np.int64)
             for n, at in [("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids")]}
    lg = sess.run(None, feeds)[0] / temp; p = np.exp(lg - lg.max()); return p / p.sum()

def clash(w, others):
    return any(w == o or (len(w) >= 5 and len(o) >= 5 and w[:5] == o[:5]) or (len(o) >= 4 and o in w) or (len(w) >= 4 and w in o) for o in others)

steps = [(x, y) for x in assoc for y in assoc[x] if x in pos and 0.18 <= float(V[pos[x]] @ V[pos[y]]) < 0.55]
rng.shuffle(steps); steps = steps[:80]
starts = [w for w in words if w in assoc and assoc[w]]
ceil, f_dir, f_rand, sense_dir, examples = [], [], [], [], []
for x, y in steps:
    arrow = V[pos[y]] - V[pos[x]]; unit = arrow / np.linalg.norm(arrow)
    move = P[pos[y]] - P[pos[x]]
    for c in rng.sample(starts, 5):
        if c in (x, y): continue
        vc = V[pos[c]]; sims = V @ vc
        pool = [j for j in np.argsort(-sims) if 0.18 <= sims[j] < 0.55 and not clash(words[j], [c, x, y])][:60]
        if len(pool) < 8: continue
        steps_c = V[pool] - vc
        ceil.append(float(np.max(steps_c @ unit / np.linalg.norm(steps_c, axis=1))))
        moves = P[pool] - P[pos[c]]
        mcos = moves @ move / (np.linalg.norm(moves, axis=1) * np.linalg.norm(move) + 1e-9)
        top = np.argsort(-mcos)[:8]                                           # best-matching moves...
        p = ask(c, [words[pool[i]] for i in top])                             # ...then the model picks the most sensible
        best = top[int(np.argmax(np.log(p + 1e-6) + 3 * mcos[top]))]
        f_dir.append(float(mcos[best])); f_rand.append(float(mcos[rng.randrange(len(pool))]))
        sense_dir.append(words[pool[best]] in assoc.get(c, set()))
        if len(examples) < 12 and rng.random() < 0.2:
            examples.append(f"  {x} -> {y}  replayed from  {c} -> {words[pool[best]]}  (move match {mcos[best]:.2f})")

print(f"ceiling: best any word can align with the raw arrow: mean {np.mean(ceil):.2f} (>0.3: {np.mean(np.array(ceil) > 0.3):.0%})")
print(f"directions version: move match mean {np.mean(f_dir):.2f} (>0.7: {np.mean(np.array(f_dir) > 0.7):.0%}) | "
      f"random neighbour {np.mean(f_rand):.2f} | associated word (LWOW) {np.mean(sense_dir):.0%}")
print("examples:"); print("\n".join(examples))
