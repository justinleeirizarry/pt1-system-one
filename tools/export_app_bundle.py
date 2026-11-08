"""Assemble everything the keyboard app needs into one folder.

  model.int8.onnx, tokenizer.json, tokenizer_config.json, temps.json   -- the System One model (contextual questions)
  word_ratings.json   -- per-word facts for a lookup table: {"dims": [...], "words": {word: [1-9 per dim]}}
                         (Claude-generated ratings: newest run wins; pitch only where rated)
  word_vectors.bin    -- word vectors for the same words (default ConceptNet Numberbatch 300, CC BY-SA 4.0: best
                         at surfacing associated words, tools/compare_embeddings.py; or --vectors glove100), float16,
                         unit length, rows in
  word_vectors.json      the order of its "words" list: candidates = nearest neighbours by dot product

Only these files ship. Never ship data/props.npy (Warriner ratings, CC BY-NC-ND).

Usage: python tools/export_app_bundle.py . runs/minilm_v4_s0 --out export/pt1-v4
"""
import argparse, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("run")
ap.add_argument("--out", required=True)
ap.add_argument("--ratings", nargs="+", default=["data/llm_labels/labels.json", "data/llm_labels/app_words.json",
                                                 "data/llm_labels/playable.json", "data/llm_labels/playable_ext.json",
                                                 "data/llm_labels/new_keepers.json"],
                help="later files win")
ap.add_argument("--words", default="data/playable.txt", help="words to include, one per line (the playable pool)")
ap.add_argument("--vectors", default="numberbatch", choices=["numberbatch", "glove100"])
ap.add_argument("--gensim-data", default=os.path.expanduser("~/gensim-data"))
a = ap.parse_args()

out = os.path.join(a.root, a.out)
os.makedirs(out, exist_ok=True)
for f in ["model.int8.onnx", "tokenizer.json", "tokenizer_config.json", "temps.json"]:
    shutil.copy(os.path.join(a.root, a.run, "onnx", f), out)

ratings, dims = {}, []
for path in a.ratings:
    if not os.path.exists(os.path.join(a.root, path)):
        print(f"skipping missing {path}"); continue
    d = json.load(open(os.path.join(a.root, path)))
    dims += [n for n, _, _ in d["dims"] if n not in dims] if "dims" in d else [k for k in next(iter(d["ratings"].values())) if k not in dims]
    for w, r in d["ratings"].items():
        ratings.setdefault(w, {}).update(r)
words = sorted({l.strip().lower() for l in open(os.path.join(a.root, a.words)) if l.strip()}) if a.words else sorted(ratings)
table = {"dims": dims, "scale": "1-9; null = not rated",
         "words": {w: [ratings[w].get(d) for d in dims] for w in words if w in ratings}}
json.dump(table, open(os.path.join(out, "word_ratings.json"), "w"), separators=(",", ":"))

import gzip, sys
import numpy as np
need = set(table["words"])
if a.vectors == "glove100":
    sys.path.insert(0, a.root)
    from prepare_data import load_glove   # reads cache/glove100.gz (public domain)
    cwd = os.getcwd(); os.chdir(a.root)
    glove = load_glove(need)
    os.chdir(cwd)
else:  # English rows of ConceptNet Numberbatch 17.06 (keys /c/en/<word>)
    glove = {}
    with gzip.open(f"{a.gensim_data}/conceptnet-numberbatch-17-06-300/conceptnet-numberbatch-17-06-300.gz", "rt",
                   encoding="utf-8", errors="ignore") as f:
        next(f)
        for line in f:
            if line.startswith("/c/en/"):
                w, rest = line.split(" ", 1)
                if w[6:] in need:
                    glove[w[6:]] = np.asarray(rest.split(), dtype=np.float32)
vw = [w for w in table["words"] if w in glove]
vec = np.stack([glove[w] for w in vw]); vec /= np.linalg.norm(vec, axis=1, keepdims=True)
vec.astype(np.float16).tofile(os.path.join(out, "word_vectors.bin"))
json.dump({"dim": vec.shape[1], "dtype": "float16", "source": a.vectors, "words": vw},
          open(os.path.join(out, "word_vectors.json"), "w"))
print(f"word_vectors: {len(vw)} words x {vec.shape[1]} (missing: {[w for w in table['words'] if w not in glove][:10]})")
size = lambda f: os.path.getsize(os.path.join(out, f)) / 1e6
print(f"{out}: " + ", ".join(f"{f} {size(f):.2f} MB" for f in sorted(os.listdir(out))))
print(f"word_ratings.json: {len(table['words'])} words x {len(dims)} dims ({', '.join(dims)})")
