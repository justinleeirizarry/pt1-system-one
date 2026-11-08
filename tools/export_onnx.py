"""Export a trained Hugging Face-encoder run to ONNX, quantize to int8, and check fidelity, size and CPU latency.

Writes runs/<name>/onnx/: model.onnx (fp32), model.int8.onnx, temps.json and the tokenizer files --
everything a browser runtime (onnxruntime-web + a tokenizer) needs. The ONNX graph returns one logit per
(question, option) pair; softmax over a question's options, after dividing by temps[type], gives the answer.

Usage: python tools/export_onnx.py . runs/minilm_v1 [--questions data/questions]
"""
import argparse, json, os, statistics, sys, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("run")
ap.add_argument("--questions", default="data/questions")
a = ap.parse_args()
sys.path.insert(0, a.root)
from train import HFTokenizer, HFEncoder, SystemOne, metrics, question_text, load_split

ck = torch.load(os.path.join(a.root, a.run, "model.pt"), map_location="cpu")
assert ck["encoder"] != "tiny", "export is for Hugging Face encoders"
tok = HFTokenizer(ck["encoder"])
model = SystemOne(HFEncoder(ck["encoder"]))
model.load_state_dict(ck["model"]); model.eval()
temps = ck["temps"]
out = os.path.join(a.root, a.run, "onnx")
os.makedirs(out, exist_ok=True)


class Graph(torch.nn.Module):  # flat tensor inputs, one logit per pair
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m({"input_ids": input_ids, "attention_mask": attention_mask, "token_type_ids": token_type_ids})


# ---------------------------------------------------------------- export + quantize
fp32, int8 = os.path.join(out, "model.onnx"), os.path.join(out, "model.int8.onnx")
ex = tok.batch([("Word: ocean Which word comes to mind first?", "water"), ("Word: ocean", "tax")])
names = ["input_ids", "attention_mask", "token_type_ids"]
# .eval() on the wrapper too: export restores the wrapper's mode afterwards, and a fresh module is in
# training mode, which would silently switch dropout back on for the fidelity check below
torch.onnx.export(Graph(model).eval(), tuple(ex[n] for n in names), fp32, input_names=names, output_names=["logits"],
                  dynamic_axes={**{n: {0: "pairs", 1: "tokens"} for n in names}, "logits": {0: "pairs"}},
                  opset_version=17, dynamo=False)
assert not model.training
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True)  # per-channel: 93% same answers as fp32 vs 87% (tools/quantize_variants.py)
tok.tok.save_pretrained(out)
json.dump({"encoder": ck["encoder"], "temps": temps, "max_len": 64,
           "input": "pair (question_text, option); question_text = state + ' ' + question"},
          open(os.path.join(out, "temps.json"), "w"), indent=2)
mb = lambda p: os.path.getsize(p) / 1e6
print(f"sizes: fp32 {mb(fp32):.1f} MB | int8 {mb(int8):.1f} MB")

# ---------------------------------------------------------------- fidelity
import onnxruntime as ort


def session(path, threads):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def onnx_logits(sess, qs, bs=64):
    rows = []
    for i in range(0, len(qs), bs):
        chunk = qs[i:i + bs]
        pairs = [(question_text(q), o) for q in chunk for o in q["options"]]
        enc = tok.batch(pairs)
        flat = sess.run(None, {n: enc[n].numpy() for n in names})[0]
        k = 0
        for q in chunk:
            rows.append(torch.from_numpy(flat[k:k + len(q["options"])].copy())); k += len(q["options"])
    return rows


evals = {s: load_split(os.path.join(a.root, a.questions, f"{s}.jsonl")) for s in ["val_words", "val_templates", "val_family"]}
s32, s8 = session(fp32, 4), session(int8, 4)
probe = evals["val_words"][:200]
with torch.no_grad():
    ref = [model({k: v for k, v in tok.batch([(question_text(q), o) for o in q["options"]]).items()}) for q in probe]
d32 = max(float((r - o).abs().max()) for r, o in zip(ref, onnx_logits(s32, probe)))
print(f"max |logit diff| torch vs onnx fp32 on 200 questions: {d32:.2e}")

report = {"size_mb": {"fp32": mb(fp32), "int8": mb(int8)}, "max_logit_diff_fp32": d32, "splits": {}}
print("calibrated accuracy / ECE, fp32 onnx -> int8 onnx:")
for name, qs in evals.items():
    m32, m8 = metrics(onnx_logits(s32, qs), qs, temps), metrics(onnx_logits(s8, qs), qs, temps)
    report["splits"][name] = {"fp32": m32, "int8": m8}
    for t in m32:
        print(f"  {name:14s} {t:7s} acc {m32[t]['acc']:.3f} -> {m8[t]['acc']:.3f} | ece {m32[t]['ece']:.3f} -> {m8[t]['ece']:.3f}")

# ---------------------------------------------------------------- latency: one question, 29 options
words = [v["word"] for v in json.load(open(os.path.join(a.root, "data", "vocab.json")))][100:129]
q = {"state": "Chain: ocean -> wave", "question": "Which word should the next key play?", "options": words}
pairs = [(question_text(q), o) for o in words]
report["latency_ms"] = {}
for path, label in [(fp32, "fp32"), (int8, "int8")]:
    for threads in (1, 4):
        sess = session(path, threads)
        for _ in range(5):
            onnx_logits(sess, [q])
        tt, mt = [], []
        for _ in range(50):
            t0 = time.perf_counter(); enc = tok.batch(pairs); t1 = time.perf_counter()
            sess.run(None, {n: enc[n].numpy() for n in names}); t2 = time.perf_counter()
            tt.append((t1 - t0) * 1e3); mt.append((t2 - t1) * 1e3)
        med, p95 = statistics.median(mt), sorted(mt)[int(0.95 * len(mt))]
        report["latency_ms"][f"{label}_{threads}thread"] = {"model_median": med, "model_p95": p95,
                                                             "tokenize_median": statistics.median(tt)}
        print(f"29 options, {label}, {threads} thread(s): model {med:.1f} ms median, {p95:.1f} ms p95"
              f" (+ tokenizing {statistics.median(tt):.1f} ms)")
json.dump(report, open(os.path.join(out, "export_report.json"), "w"), indent=2)
print(f"saved to {out}/")
