"""Time MiniLM training steps using train.py's own functions.
Usage: python tools/bench.py . [--steps N] [--batch B] [--questions data/questions] [--amp]"""
import argparse, contextlib, json, os, sys, time
import torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--amp", action="store_true")
ap.add_argument("--steps", type=int, default=100); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--questions", default="data/questions")
a = ap.parse_args()
sys.path.insert(0, a.root)
import train as T

name = "sentence-transformers/all-MiniLM-L6-v2"
dev = "mps"
qs = T.load_split(os.path.join(a.root, a.questions, "train.jsonl"))[: (a.steps + 10) * a.batch]
tok = T.HFTokenizer(name)
model = T.SystemOne(T.HFEncoder(name)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
amp = (lambda: torch.autocast("mps", dtype=torch.bfloat16)) if a.amp else contextlib.nullcontext

def step(chunk):
    with amp():
        logits = T.score_questions(model, tok, chunk, dev)
    if hasattr(T, "targets"):
        tgt = T.targets(chunk, logits)
    else:
        tgt = torch.zeros_like(logits)
        for qi, q in enumerate(chunk):
            tgt[qi, :len(q["options"])] = torch.tensor(T.soft_target(q))
    logp = F.log_softmax(logits.float(), -1).masked_fill(torch.isinf(logits), 0.0)
    loss = -(tgt * logp).sum(-1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss

model.train()
chunks = [qs[i:i + a.batch] for i in range(0, len(qs), a.batch)]
for c in chunks[:10]: step(c)              # warm-up
torch.mps.synchronize(); t0 = time.time()
for c in chunks[10:10 + a.steps]: loss = step(c)
torch.mps.synchronize(); dt = (time.time() - t0) / a.steps
tok_t = time.time()
for c in chunks[10:10 + a.steps]:
    tok.batch([(T.question_text(q), o) for q in c for o in q["options"]])
tok_dt = (time.time() - tok_t) / a.steps
n_train, epochs = sum(1 for _ in open(os.path.join(a.root, a.questions, "train.jsonl"))), 2
print(f"amp={a.amp}: {dt*1000:.0f} ms/step (tokenizing {tok_dt*1000:.1f} ms of it), final loss {loss.item():.3f}")
print(f"  -> full run ({n_train} questions x {epochs} epochs, batch {a.batch}): ~{dt*n_train*epochs/a.batch/60:.0f} min of training steps")
