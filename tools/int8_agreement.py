"""Shipped int8 vs fp32 for v5: same-answer rate per eval split (sampling as in tools/quantize_variants.py)."""
import json, os, sys
import numpy as np, onnxruntime as ort
# Usage: python tools/int8_agreement.py .   (writes runs/minilm_v5_s0/onnx/int8_agreement.json)
root = sys.argv[1]; sys.path.insert(0, root)
from train import HFTokenizer, question_text
d = os.path.join(root, "runs/minilm_v5_s0/onnx")
meta = json.load(open(os.path.join(d, "temps.json"))); tok = HFTokenizer(meta["encoder"])
names = ["input_ids", "attention_mask", "token_type_ids"]
def sess(p):
    o = ort.SessionOptions(); o.intra_op_num_threads = 4
    return ort.InferenceSession(p, o, providers=["CPUExecutionProvider"])
def probs(s, qs, bs=64):
    out = []
    for i in range(0, len(qs), bs):
        ch = qs[i:i+bs]; enc = tok.batch([(question_text(q), o) for q in ch for o in q["options"]])
        fl = s.run(None, {n: enc[n].numpy() for n in names})[0].astype(np.float64).reshape(-1); k = 0
        for q in ch:
            lg = fl[k:k+len(q["options"])] / meta["temps"][q["type"]]; k += len(q["options"])
            p = np.exp(lg - lg.max()); out.append(p / p.sum())
    return out
rng = np.random.default_rng(0); load = lambda p: [json.loads(l) for l in open(os.path.join(root, p))]
evals = {}
for s in ["val_words", "val_templates", "val_family", "val_unanswerable", "val_llm", "val_llm_templates", "val_llm_unseen"]:
    p = f"data/questions/{s}.jsonl"
    if os.path.exists(os.path.join(root, p)):
        qs = load(p); evals[s] = [qs[i] for i in rng.choice(len(qs), min(2000, len(qs)), replace=False)]
evals["keyboard"] = load("eval/keyboard_eval.jsonl")
f, q = sess(os.path.join(d, "model.onnx")), sess(os.path.join(root, "export/pt1-v5/model.int8.onnx"))
rep, tot, n = {}, 0, 0
for s, qs in evals.items():
    same = [a.argmax() == b.argmax() for a, b in zip(probs(f, qs), probs(q, qs))]
    rep[s] = {"n": len(qs), "same_answer": float(np.mean(same))}; tot += sum(same); n += len(qs)
    print(f"{s:20s} n={len(qs):5d} same {np.mean(same):.3f}")
rep["all"] = {"n": n, "same_answer": tot / n}; print(f"{'all':20s} n={n:5d} same {tot/n:.3f}")
json.dump(rep, open(os.path.join(d, "int8_agreement.json"), "w"), indent=2)
