"""Export each playable word's position along 5 named directions, for the app's "shapes -> shapes" echo.

The directions are learned from the Claude ratings: ridge regression of the standardised ratings for brightness,
warmth, arousal (energy), weight and valence (mood) on the Numberbatch word vectors -- the same recipe as
tools/experiment_offsets2.py / experiment_offsets3.py, so the app gets exactly the positions the experiments measured.
A step a -> b is described by its move P[b] - P[a] (5 numbers); a repeated motif replays that move from a new word.

Writes into the bundle (default export/pt1-v5):
  word_directions.bin   float32, words x 5, row order = word_vectors.json "words"
  word_directions.json  {"dims", "labels", "r", "dtype", "count", ...}

Usage: .venv/bin/python tools/export_directions.py . [--bundle export/pt1-v5]
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--bundle", default="export/pt1-v5")
ap.add_argument("--lam", type=float, default=10.0, help="ridge strength (as in the experiments)")
a = ap.parse_args()
B = os.path.join(a.root, a.bundle)

meta = json.load(open(f"{B}/word_vectors.json")); words = meta["words"]
V = np.fromfile(f"{B}/word_vectors.bin", dtype=np.float16).astype(np.float32).reshape(len(words), meta["dim"])
R = json.load(open(f"{B}/word_ratings.json")); rd = R["dims"]
missing = [w for w in words if w not in R["words"]]
assert not missing, f"words without ratings: {missing[:10]}"

DIMS = ["brightness", "warmth", "arousal", "weight", "valence"]
LABELS = {"brightness": ["dark", "bright"], "warmth": ["cold", "warm"], "arousal": ["calm", "energetic"],
          "weight": ["light", "heavy"], "valence": ["sad", "happy"]}
Y = np.array([[R["words"][w][rd.index(q)] for q in DIMS] for w in words], dtype=np.float32)
Y = (Y - Y.mean(0)) / Y.std(0)
Wd = np.linalg.solve(V.T @ V + a.lam * np.eye(V.shape[1]), V.T @ Y)      # 300 x 5
P = (V @ Wd).astype(np.float32)                                            # words x 5, in rating standard deviations
r = {q: round(float(np.corrcoef(P[:, i], Y[:, i])[0, 1]), 3) for i, q in enumerate(DIMS)}

P.tofile(f"{B}/word_directions.bin")
json.dump({"dims": DIMS, "labels": {q: LABELS[q] for q in DIMS}, "dtype": "float32", "count": len(words),
           "order": "word_vectors.json words", "units": "standard deviations of the Claude rating",
           "method": f"ridge regression (lambda {a.lam}) of standardised Claude ratings on Numberbatch vectors",
           "r": r}, open(f"{B}/word_directions.json", "w"), indent=1)
print(f"word_directions: {len(words)} words x {len(DIMS)} ({P.nbytes / 1024:.0f} KB), fit r (in-sample): {r}")
