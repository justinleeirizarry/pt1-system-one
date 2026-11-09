"""Tuning sweep for "shapes -> shapes" (follow-up to experiment_offsets2.py).

experiment_offsets2.py showed that a step a -> b can be replayed from another word c as a *move along 5 named
directions* (brightness, warmth, energy, weight, mood): move match 0.74, but at one hand-picked setting (model
chooses among the 8 best-matching words, move match weighted 3x) only 29% of picks were words the association
data (LWOW) links to c, vs 38% for the app's normal step. This script sweeps that setting and checks motifs.

Fairer than experiment 2: candidates come from the step's own band (the app's close / medium distances, not one wide
0.18-0.55 band), and the "app" baseline is rebuilt here the way the app picks (12 words spread across the band,
model chooses), so both numbers come from the same steps and starts.

1. Single steps: for each real LWOW step x -> y and start c, pool = c's 60 most similar words inside the step's band.
   Rank the pool by move match, give the top K to the model, pick argmax(log p_model + w * move_match).
   Sweep K (how many go to the model) and w (how much move match counts against the model's judgement).
   The model scores each (chain, option) pair independently, so one call on the top 29 serves every K and w
   (log p within the top K = logit - logsumexp over those K).
2. Motifs: real 3- and 4-word LWOW chains (each link at a close / medium distance), replayed step by step from c
   with the chain so far as context. Per-step move match, and the shape match of the whole motif (cosine between
   the concatenated moves), for a few settings.

Usage: .venv/bin/python tools/experiment_offsets3.py .   (CPU, a few minutes, no API calls)
"""
import json, os, random, sys, time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

root = sys.argv[1]; B = os.path.join(root, "export/pt1-v5")
rng = random.Random(3)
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

# --- the 5 named directions (same recipe as experiment 2)
DIMS = ["brightness", "warmth", "arousal", "weight", "valence"]
Y = np.array([[R["words"][w][rd.index(q)] for q in DIMS] for w in words], dtype=np.float32)
Y = (Y - Y.mean(0)) / Y.std(0)
Wd = np.linalg.solve(V.T @ V + 10.0 * np.eye(V.shape[1]), V.T @ Y)
P = V @ Wd

BANDS = {"close": (0.30, 0.55), "medium": (0.18, 0.30)}       # app's brain.ts BANDS (far: LWOW links rarely that far)
band_of = lambda s: next((b for b, (lo, hi) in BANDS.items() if lo <= s < hi), None)

tok = Tokenizer.from_file(f"{B}/tokenizer.json"); tok.enable_padding(); tok.enable_truncation(64)
sess = ort.InferenceSession(f"{B}/model.int8.onnx", providers=["CPUExecutionProvider"])
temp = json.load(open(f"{B}/temps.json"))["temps"]["choice"]
n_calls = 0
def logits(chain, opts):
    """Per-option scores; the app's context string (last 3 words)."""
    global n_calls; n_calls += 1
    ctx = f"Chain: {' -> '.join(chain[-3:])} Which word should the next key play?"
    enc = tok.encode_batch([(ctx, o) for o in opts])
    feeds = {n: np.array([getattr(e, at) for e in enc], dtype=np.int64)
             for n, at in [("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids")]}
    return sess.run(None, feeds)[0].reshape(-1) / temp

def logp_within(lg):
    m = lg.max(); return lg - (m + np.log(np.exp(lg - m).sum()))

def clash(w, others):
    return any(w == o or (len(w) >= 5 and len(o) >= 5 and w[:5] == o[:5]) or (len(o) >= 4 and o in w) or (len(w) >= 4 and w in o) for o in others)

def band_pool(c, band, excl, n=60):
    lo, hi = BANDS[band]; sims = V @ V[pos[c]]
    return [j for j in np.argsort(-sims) if lo <= sims[j] < hi and not clash(words[j], excl)][:n], sims

def app_pick(chain, band, excl):
    """The app's normal step: 12 words spread across the band (by pitch thirds), model chooses."""
    c = chain[-1]; lo, hi = BANDS[band]; sims = V @ V[pos[c]]
    pool = [j for j in np.argsort(-sims) if lo <= sims[j] < hi and not clash(words[j], excl)]
    third = lambda j: (lambda p: 0 if p <= 4 else 2 if p >= 6 else 1)(R["words"][words[j]][rd.index("pitch")])
    spread = lambda xs, n: xs if len(xs) <= n else [xs[round(k * (len(xs) - 1) / (n - 1))] for k in range(n)]
    picked = [j for s in (0, 1, 2) for j in spread([j for j in pool if third(j) == s], 4)]
    picked += [j for j in pool if j not in picked][: 12 - len(picked)]
    if not picked: return None
    return picked[int(np.argmax(logits(chain, [words[j] for j in picked])))]

def mcos(moves, target):
    return moves @ target / (np.linalg.norm(moves, axis=1) * np.linalg.norm(target) + 1e-9)

KS, WS = [4, 8, 16, 29], [0, 0.5, 1, 2, 3, 5]
t0 = time.time()

# ---------------- 1. single steps
steps = [(x, y) for x in sorted(assoc) for y in sorted(assoc[x]) if x in pos and band_of(float(V[pos[x]] @ V[pos[y]]))]
rng.shuffle(steps); steps = steps[:150]
starts = [w for w in words if w in assoc and assoc[w]]
grid = {(K, w): {"m": [], "linked": []} for K in KS for w in WS}
base = {"m": [], "linked": []}; rand_m = []
ex = {}
for x, y in steps:
    band = band_of(float(V[pos[x]] @ V[pos[y]])); move = P[pos[y]] - P[pos[x]]
    for c in rng.sample(starts, 4):
        if c in (x, y): continue
        excl = [c, x, y]
        pool, _ = band_pool(c, band, excl)
        if len(pool) < 29: continue
        m = mcos(P[pool] - P[pos[c]], move)
        order = np.argsort(-m)[:29]
        lg = logits([c], [words[pool[i]] for i in order])
        for K in KS:
            lpK = logp_within(lg[:K])
            for w in WS:
                b = int(np.argmax(lpK + w * m[order[:K]]))
                d = words[pool[order[b]]]
                grid[(K, w)]["m"].append(float(m[order[b]])); grid[(K, w)]["linked"].append(d in assoc[c])
                if (K, w) not in ex: ex[(K, w)] = []
                if len(ex[(K, w)]) < 40: ex[(K, w)].append((x, y, c, d, float(m[order[b]])))
        rand_m.append(float(m[rng.randrange(len(pool))]))
        j = app_pick([c], band, excl)
        if j is not None:
            base["m"].append(float(mcos((P[j] - P[pos[c]])[None], move)[0])); base["linked"].append(words[j] in assoc[c])

n1 = len(rand_m)
print(f"== 1. single steps: {n1} replays ({len(steps)} real steps x up to 4 starts), {time.time() - t0:.0f}s\n")
print(f"app's normal step (no shape):   move match {np.mean(base['m']):.2f} | linked {np.mean(base['linked']):.0%}")
print(f"random word from the same pool: move match {np.mean(rand_m):.2f}\n")
print("K = words the model chooses among; w = how much move match counts against the model's judgement")
print(" K    w  | move match  >0.7  | linked")
rows = []
for K in KS:
    for w in WS:
        g = grid[(K, w)]; mm, hi, ln = np.mean(g["m"]), np.mean(np.array(g["m"]) > 0.7), np.mean(g["linked"])
        rows.append((K, w, mm, hi, ln))
        print(f"{K:2d}  {w:4.1f}  |   {mm:.2f}      {hi:4.0%}  |  {ln:4.0%}")
se = np.sqrt(0.35 * 0.65 / n1)
print(f"(linked: +-{se:.0%} standard error at this sample size)\n")

# recommended: highest linked rate among settings with move match >= 0.70; else the best move match
ok = [r for r in rows if r[2] >= 0.70]
rec = max(ok, key=lambda r: (r[4], r[2])) if ok else max(rows, key=lambda r: r[2])
print(f"recommended: K={rec[0]}, w={rec[1]} -> move match {rec[2]:.2f}, linked {rec[4]:.0%} "
      f"(app's normal step: {np.mean(base['linked']):.0%})")
print("examples at the recommended setting:")
for x, y, c, d, mm in rng.sample(ex[(rec[0], rec[1])], 10):
    print(f"  {x} -> {y}   replayed from   {c} -> {d}   (move match {mm:.2f})")

# ---------------- 2. motifs
def chains_of(n, limit):
    out = []
    heads = [w for w in sorted(assoc) if w in pos]; rng.shuffle(heads)
    for h in heads:
        ch = [h]
        while len(ch) < n:
            nxt = [z for z in assoc.get(ch[-1], ()) if z in pos and not clash(z, ch)
                   and band_of(float(V[pos[ch[-1]]] @ V[pos[z]]))]
            if not nxt: break
            ch.append(rng.choice(sorted(nxt)))
        if len(ch) == n: out.append(ch)
        if len(out) >= limit: break
    return out

SETTINGS = sorted({(8, 3.0), (8, 5.0), (16, 2.0), (16, 5.0), (29, 3.0), (rec[0], rec[1])})
SHOW = [(16, 5.0), (8, 5.0)]   # example paths side by side, same motif and start
print(f"\n== 2. motifs (step by step, chain so far as context)")
for n in (3, 4):
    motifs = chains_of(n, 80); shown = 0
    res = {s: {"step": [], "shape": [], "linked": []} for s in SETTINGS}
    for mo in motifs:
        omoves = [P[pos[b]] - P[pos[a]] for a, b in zip(mo, mo[1:])]
        obands = [band_of(float(V[pos[a]] @ V[pos[b]])) for a, b in zip(mo, mo[1:])]
        for c in rng.sample(starts, 3):
            if clash(c, mo): continue
            paths = {}
            for (K, w) in SETTINGS:
                path = [c]; ok_ = True
                for mv, band in zip(omoves, obands):
                    pool, _ = band_pool(path[-1], band, path + mo)
                    if len(pool) < K: ok_ = False; break
                    m = mcos(P[pool] - P[pos[path[-1]]], mv); order = np.argsort(-m)[:K]
                    b = int(np.argmax(logp_within(logits(path, [words[pool[i]] for i in order])) + w * m[order]))
                    res[(K, w)]["linked"].append(words[pool[order[b]]] in assoc.get(path[-1], set()))
                    res[(K, w)]["step"].append(float(m[order[b]])); path.append(words[pool[order[b]]])
                if not ok_: continue
                rmoves = np.concatenate([P[pos[b]] - P[pos[a]] for a, b in zip(path, path[1:])])
                res[(K, w)]["shape"].append(float(mcos(rmoves[None], np.concatenate(omoves))[0]))
                paths[(K, w)] = (path, res[(K, w)]["shape"][-1])
            if shown < 4 and all(t in paths for t in SHOW):
                shown += 1; print(f"  {' -> '.join(mo)}")
                for t in SHOW:
                    print(f"     K={t[0]:2d} w={t[1]:.0f}: {' -> '.join(paths[t][0])}   (shape match {paths[t][1]:.2f})")
    print(f"{n}-word motifs ({len(motifs)} motifs x up to 3 starts; linked: +-3% standard error):")
    for s in SETTINGS:
        r = res[s]
        print(f"  K={s[0]:2d} w={s[1]:.1f} | step move match {np.mean(r['step']):.2f} | whole-shape match "
              f"{np.mean(r['shape']):.2f} (>0.7: {np.mean(np.array(r['shape']) > 0.7):.0%}) | linked {np.mean(r['linked']):.0%}"
              f" | n={len(r['shape'])}")
print(f"\n{n_calls} model calls, {time.time() - t0:.0f}s")
