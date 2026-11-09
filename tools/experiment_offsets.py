"""Experiment: can a word step be replayed somewhere else in meaning space? (go / no-go for "shapes -> shapes")

A step a -> b (a real association, e.g. ocean -> sailor) is an arrow v(b) - v(a) in the word vectors. Replaying it
from another word c means aiming at t = v(c) + arrow and playing a real word d near t. Compares:
  echo     candidates = playable words nearest the target t; the model picks (score = its log-probability
           + closeness to t)
  baseline what the app does now: candidates at the same distance from c as b was from a (the step's band); the
           model picks
Measures, per replay:
  fidelity  cos(v(d) - v(c), arrow): does the new step point the same way as the original?
  sense     is d a word the association data (LWOW) links to c?  (only where c has association data)
  fit       the model's probability for d among its candidates (relative to uniform)

Usage: python tools/experiment_offsets.py . [--steps 80] [--starts 5]
"""
import argparse, json, os, random
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--bundle", default="export/pt1-v5")
ap.add_argument("--steps", type=int, default=80)
ap.add_argument("--starts", type=int, default=5)
ap.add_argument("--k", type=int, default=16, help="candidates per replay")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = random.Random(a.seed)
B = os.path.join(a.root, a.bundle)

meta = json.load(open(f"{B}/word_vectors.json")); words = meta["words"]
V = np.fromfile(f"{B}/word_vectors.bin", dtype=np.float16).astype(np.float32).reshape(len(words), meta["dim"])
pos = {w: i for i, w in enumerate(words)}

# LWOW direct associations among playable words
vocab = [v["word"] for v in json.load(open(f"{a.root}/data/vocab.json"))]
assoc = {}
for f in ("assoc_train.npz", "assoc_val.npz"):
    d = np.load(f"{a.root}/data/{f}")
    for k in range(len(d["offsets"]) - 1):
        s = slice(d["offsets"][k], d["offsets"][k + 1])
        c = vocab[int(d["cue"][d["offsets"][k]])]
        assoc[c] = {vocab[j] for j, t in zip(d["cand"][s], d["t_near"][s]) if t > 0 and vocab[j] in pos}

BANDS = {"close": (0.30, 0.55), "medium": (0.18, 0.30)}
band_of = lambda s: next((b for b, (lo, hi) in BANDS.items() if lo <= s < hi), None)

tok = Tokenizer.from_file(f"{B}/tokenizer.json"); tok.enable_padding(); tok.enable_truncation(64)
sess = ort.InferenceSession(f"{B}/model.int8.onnx", providers=["CPUExecutionProvider"])
temp = json.load(open(f"{B}/temps.json"))["temps"]["choice"]


def ask(chain, options):
    enc = tok.encode_batch([(f"Chain: {' -> '.join(chain)} Which word should the next key play?", o) for o in options])
    feeds = {n: np.array([getattr(e, at) for e in enc], dtype=np.int64)
             for n, at in [("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids")]}
    lg = sess.run(None, feeds)[0] / temp
    p = np.exp(lg - lg.max()); return p / p.sum()


def stem_clash(w, others):
    return any(w == o or (len(w) >= 5 and len(o) >= 5 and w[:5] == o[:5]) or (len(o) >= 4 and o in w) or (len(w) >= 4 and w in o)
               for o in others)


def pick(chain, cands, target=None, w_target=4.0):
    p = ask(chain, cands)
    score = np.log(p + 1e-6)
    if target is not None:
        score = score + w_target * np.array([V[pos[c]] @ target for c in cands])
    i = int(np.argmax(score))
    return cands[i], float(p[i] * len(cands))       # fit: probability relative to uniform


# real steps a -> b at the app's close / medium distances
steps = [(x, y) for x in assoc for y in assoc[x] if x in pos and band_of(float(V[pos[x]] @ V[pos[y]]))]
rng.shuffle(steps); steps = steps[: a.steps]
starts_pool = [w for w in words if w in assoc and assoc[w]]          # starts with association data, so sense is measurable

res = {"echo": [], "baseline": []}
examples = []
for x, y in steps:
    arrow = V[pos[y]] - V[pos[x]]
    unit = arrow / np.linalg.norm(arrow)
    lo, hi = BANDS[band_of(float(V[pos[x]] @ V[pos[y]]))]
    for c in rng.sample(starts_pool, a.starts):
        if c in (x, y):
            continue
        vc = V[pos[c]]
        excl = [c, x, y]
        sims_c = V @ vc
        # echo: nearest to the target point
        t = vc + arrow; t /= np.linalg.norm(t)
        order = np.argsort(-(V @ t))
        echo_c = [words[j] for j in order if not stem_clash(words[j], excl)][: a.k]
        # baseline: same band around c (what the app does now)
        band = [words[j] for j in np.argsort(-sims_c) if lo <= sims_c[j] < hi and not stem_clash(words[j], excl)]
        base_c = band[:: max(1, len(band) // a.k)][: a.k] if band else []
        for name, cands, target in (("echo", echo_c, t), ("baseline", base_c, None)):
            if not cands:
                continue
            d, fit = pick([c], cands, target)
            step = V[pos[d]] - vc
            res[name].append({"fidelity": float(step @ unit / np.linalg.norm(step)),
                              "sense": d in assoc.get(c, set()), "fit": fit})
            if name == "echo" and len(examples) < 14 and rng.random() < 0.25:
                examples.append(f"  {x} -> {y}   replayed from  {c} -> {d}   (fidelity {res[name][-1]['fidelity']:.2f})")

for name, r in res.items():
    f = np.array([z["fidelity"] for z in r])
    print(f"{name:9s} n={len(r):4d} | fidelity mean {f.mean():.2f} (>0.3: {np.mean(f > 0.3):.0%}) | "
          f"associated word (LWOW) {np.mean([z['sense'] for z in r]):.0%} | model fit x{np.mean([z['fit'] for z in r]):.1f} uniform")
print("examples (echo):"); print("\n".join(examples))
