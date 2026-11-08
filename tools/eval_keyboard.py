"""Score runs on the hand-written keyboard questions (eval/keyboard_eval.jsonl).

These are the questions the PT-1 app will actually ask (next word, chain coherence, timbre, rubrics it was
never trained on, key mapping) plus "no good answer" questions, where the honest output is spread-out
probability. The answers are human judgments: edit the file to disagree.

Per category: accuracy (score questions also within one level), mean confidence, and, for questions
with no good answer, how far confidence sits above the uniform 1/k.
Writes runs/<name>/keyboard_eval.json.

Usage: python tools/eval_keyboard.py . runs/minilm_v1 [runs/other ...] [--show N]
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_run

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("runs", nargs="+")
ap.add_argument("--file", default="eval/keyboard_eval.jsonl")
ap.add_argument("--show", type=int, default=6, help="print the N most confident wrong answers")
a = ap.parse_args()
sys.path.insert(0, a.root)
from train import collect

qs = [json.loads(l) for l in open(os.path.join(a.root, a.file))]
device = "mps" if torch.backends.mps.is_available() else "cpu"
for run in a.runs:
    model, tok, temps = load_run(a.root, run, device)
    rows = defaultdict(list)
    wrong = []
    for lg, q in zip(collect(model, tok, qs, device), qs):
        p = F.softmax(lg / temps[q["type"]], -1).numpy()
        pred, conf = int(p.argmax()), float(p.max())
        r = {"conf": conf, "uniform": 1 / len(p)}
        if q["answer"] is not None:
            r["correct"] = pred == q["answer"]
            r["within1"] = abs(pred - q["answer"]) <= 1
            if not r["correct"]:
                wrong.append((conf, q, q["options"][pred]))
        rows[q["category"]].append(r)
    report = {}
    print(f"== {run}")
    for cat, rs in rows.items():
        conf = np.mean([r["conf"] for r in rs])
        if "correct" in rs[0]:
            e = {"n": len(rs), "acc": float(np.mean([r["correct"] for r in rs])), "mean_conf": float(conf)}
            extra = ""
            if cat == "new_rubric":
                e["within1"] = float(np.mean([r["within1"] for r in rs])); extra = f" within1 {e['within1']:.2f}"
            print(f"  {cat:16s} n={e['n']:3d} acc {e['acc']:.2f}{extra} | mean confidence {conf:.2f}")
        else:
            uni = np.mean([r["uniform"] for r in rs])
            e = {"n": len(rs), "mean_conf": float(conf), "uniform": float(uni)}
            print(f"  {cat:16s} n={e['n']:3d} mean confidence {conf:.2f} (honest ~ {uni:.2f})")
        report[cat] = e
    print(f"  most confident wrong answers:")
    for conf, q, got in sorted(wrong, key=lambda x: -x[0])[:a.show]:
        print(f"    {conf:.2f} {q['state']} | {q['question']} -> {got!r} (expected {q['options'][q['answer']]!r})")
    json.dump(report, open(os.path.join(a.root, run, "keyboard_eval.json"), "w"), indent=2)
