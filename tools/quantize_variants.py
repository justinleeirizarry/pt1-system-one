"""Compare ways of shrinking an exported model: size, CPU speed, and how faithfully each copies the fp32 model.

Needs runs/<name>/onnx/model.onnx from tools/export_onnx.py. Writes variants next to it as model.<variant>.onnx
and a summary to quantize_report.json. Fidelity = how often a variant picks the same answer as fp32, over a sample
of every eval split -- far less noisy than accuracy on the small keyboard categories, which is also reported.

Usage: python tools/quantize_variants.py . runs/minilm_v4_s0 [--sample 2000]
"""
import argparse, json, os, statistics, sys, time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("run")
ap.add_argument("--sample", type=int, default=2000, help="questions per eval split")
a = ap.parse_args()
sys.path.insert(0, a.root)
from train import HFTokenizer, question_text

d = os.path.join(a.root, a.run, "onnx")
fp32 = os.path.join(d, "model.onnx")
meta = json.load(open(os.path.join(d, "temps.json")))
tok = HFTokenizer(meta["encoder"])
names = ["input_ids", "attention_mask", "token_type_ids"]
graph = onnx.load(fp32)
nodes = [n.name for n in graph.graph.node]
last_layer_and_head = [n for n in nodes if "/layer.5/" in n or n.startswith("/m/head/")]


def build(name):
    path = os.path.join(d, f"model.{name}.onnx")
    if name == "int8":
        quantize_dynamic(fp32, path, weight_type=QuantType.QInt8)
    elif name == "int8_per_channel":
        quantize_dynamic(fp32, path, weight_type=QuantType.QInt8, per_channel=True)
    elif name == "int8_keep_last_fp32":       # last encoder layer and scoring head stay full precision
        quantize_dynamic(fp32, path, weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=last_layer_and_head)
    elif name == "int8_embeddings_fp32":      # only the transformer's matrix multiplies are quantized
        quantize_dynamic(fp32, path, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
    elif name == "fp16":
        from onnxconverter_common import float16
        # Cast nodes stay fp32: converting them leaves their target type inconsistent and the model won't load
        onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True,
                                                   op_block_list=float16.DEFAULT_OP_BLOCK_LIST + ["Cast"]), path)
    return path


def session(path, threads=4):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def probs(sess, qs, bs=64):
    out = []
    for i in range(0, len(qs), bs):
        chunk = qs[i:i + bs]
        enc = tok.batch([(question_text(q), o) for q in chunk for o in q["options"]])
        flat = sess.run(None, {n: enc[n].numpy() for n in names})[0].astype(np.float64)
        k = 0
        for q in chunk:
            lg = flat[k:k + len(q["options"])] / meta["temps"][q["type"]]; k += len(q["options"])
            p = np.exp(lg - lg.max()); out.append(p / p.sum())
    return out


rng = np.random.default_rng(0)
load = lambda p: [json.loads(l) for l in open(os.path.join(a.root, p))]
evals = {}
for s in ["val_words", "val_templates", "val_family", "val_unanswerable", "val_llm", "val_llm_templates", "val_llm_unseen"]:
    p = os.path.join("data", "questions", f"{s}.jsonl")
    if os.path.exists(os.path.join(a.root, p)):
        qs = load(p)
        evals[s] = [qs[i] for i in rng.choice(len(qs), min(a.sample, len(qs)), replace=False)]
evals["keyboard"] = load("eval/keyboard_eval.jsonl")
everything = [q for qs in evals.values() for q in qs]
ref = probs(session(fp32), everything)
words = [v["word"] for v in json.load(open(os.path.join(a.root, "data", "vocab.json")))][100:129]
q29 = {"state": "Chain: ocean -> wave", "question": "Which word should the next key play?", "options": words, "type": "choice"}

report = {}
print(f"fidelity vs fp32 over {len(everything)} questions; keyboard accuracy by category; latency for 29 options, 1 thread")
for name in ["fp32", "int8", "int8_per_channel", "int8_keep_last_fp32", "int8_embeddings_fp32", "fp16"]:
    try:
        path = fp32 if name == "fp32" else build(name)
        got = probs(session(path), everything)
    except Exception as e:  # report and carry on with the other variants
        print(f"  {name:22s} failed: {str(e).splitlines()[0][:120]}")
        continue
    same = np.mean([g.argmax() == r.argmax() for g, r in zip(got, ref)])
    dp = np.mean([abs(g.max() - r.max()) for g, r in zip(got, ref)])
    kb, kp = evals["keyboard"], got[-len(evals["keyboard"]):]
    acc = {c: float(np.mean([p.argmax() == q["answer"] for p, q in zip(kp, kb) if q["category"] == c]))
           for c in ["next_word", "coherence", "timbre", "new_rubric", "key_mapping"]}
    na = float(np.mean([p.max() for p, q in zip(kp, kb) if q["answer"] is None]))
    s1 = session(path, threads=1)
    for _ in range(3): probs(s1, [q29])
    ms = []
    for _ in range(30):
        t0 = time.perf_counter(); probs(s1, [q29]); ms.append((time.perf_counter() - t0) * 1e3)
    report[name] = {"size_mb": os.path.getsize(path) / 1e6, "same_answer_as_fp32": float(same), "mean_conf_change": float(dp),
                    "keyboard": acc, "keyboard_no_answer_conf": na, "latency_ms_1thread": statistics.median(ms)}
    print(f"  {name:22s} {os.path.getsize(path)/1e6:5.1f} MB | same answer {same:.3f} | conf change {dp:.3f} | "
          f"{statistics.median(ms):5.1f} ms | kb " + " ".join(f"{k[:6]} {v:.2f}" for k, v in acc.items()) + f" NA {na:.2f}")
json.dump(report, open(os.path.join(d, "quantize_report.json"), "w"), indent=2)
