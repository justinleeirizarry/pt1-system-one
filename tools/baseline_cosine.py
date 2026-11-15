"""Untuned all-MiniLM-L6-v2 baseline on the keyboard eval: cosine(left text, option), argmax.
Two left texts: 'state question' (what the model sees) and the chain words only (kinder to the baseline)."""
import json, re, collections, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
name = "sentence-transformers/all-MiniLM-L6-v2"
tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval()
def emb(texts):
    with torch.no_grad():
        e = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        h = m(**e).last_hidden_state; mask = e["attention_mask"].unsqueeze(-1)
        v = (h * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(v, dim=-1).numpy()
qs = [json.loads(l) for l in open("eval/keyboard_eval.jsonl")]
for label, left in [("state+question", lambda q: f"{q['state']} {q['question']}".strip()),
                    ("state words only", lambda q: re.sub(r"^Chain:|->", " ", q["state"]).strip() or q["question"])]:
    res = collections.defaultdict(list)
    for q in qs:
        if q["answer"] is None: continue
        s = emb([left(q)]) @ emb(q["options"]).T
        pred = int(s.argmax())
        res[q["category"]].append((pred == q["answer"], abs(pred - q["answer"]) <= 1))
    print("==", label)
    for c, r in res.items():
        print(f"  {c:16s} n={len(r):3d} acc {np.mean([x[0] for x in r]):.2f} within1 {np.mean([x[1] for x in r]):.2f}")
