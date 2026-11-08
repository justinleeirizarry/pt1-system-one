"""
PT-1 System One -- training, calibration and evaluation.

Model: every (state, question, option) is encoded as one sequence, a linear head gives it a
logit, and a softmax over the options of a question gives the answer distribution. All options
are scored in one parallel pass; there is no text generation.
  choice -> distribution over options
  score  -> distribution over rubric levels (+ expected level)
  noul   -> options ["no", "yes"], so P(yes) is the calibrated probability

Encoders:
  --encoder tiny                          small from-scratch transformer, word-level, GloVe-initialised
                                          (runs on a laptop CPU in minutes; what the sandbox tests)
  --encoder sentence-transformers/all-MiniLM-L6-v2   any Hugging Face encoder (the real run)

After training, a temperature per question type is fitted on val_words (calibration), then every
split is scored for accuracy and expected calibration error (ECE).

Usage:
  python train.py --encoder tiny --epochs 3
  python train.py --encoder sentence-transformers/all-MiniLM-L6-v2 --epochs 2 --batch 32 --lr 3e-5
"""
import argparse, json, math, os, random, re, sys, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TYPES = ["choice", "score", "noul"]


# ================================================================ data
def load_split(path, limit=None):
    qs = [json.loads(l) for l in open(path)]
    return qs[:limit] if limit else qs


def soft_target(q):
    k = len(q["options"])
    if "target" in q:  # graded target: several good options, weighted
        return np.asarray(q["target"], np.float32)
    if q["answer"] is None:  # no right answer: spread evenly
        return np.full(k, 1 / k, np.float32)
    t = np.zeros(k, np.float32)
    if q["type"] == "score":  # ordinal smoothing: neighbours get a little mass
        t[q["answer"]] = 0.7
        for d in (-1, 1):
            if 0 <= q["answer"] + d < k:
                t[q["answer"] + d] = 0.15
        return t / t.sum()
    t[q["answer"]] = 1.0
    return t


# ================================================================ tiny encoder
class WordTokenizer:
    SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]

    def __init__(self, words):
        self.itos = self.SPECIAL + sorted(set(words) - set(self.SPECIAL))
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @staticmethod
    def split(text):
        return re.findall(r"[a-z]+|->|[?:,]", text.lower())

    def encode(self, a, b, max_len=48):
        ids = [2] + [self.stoi.get(t, 1) for t in self.split(a)] + [3] + \
              [self.stoi.get(t, 1) for t in self.split(b)] + [3]
        return ids[:max_len]

    def batch(self, pairs, max_len=48):
        enc = [self.encode(a, b, max_len) for a, b in pairs]
        L = max(len(e) for e in enc)
        ids = torch.zeros(len(enc), L, dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = torch.tensor(e)
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


class TinyEncoder(nn.Module):
    def __init__(self, tok, glove_words, glove_vecs, d=128, layers=2, heads=4):
        super().__init__()
        n = len(tok.itos)
        self.emb = nn.Embedding(n, d, padding_idx=0)
        # initialise word embeddings from GloVe through a fixed random projection
        proj = torch.randn(glove_vecs.shape[1], d) / math.sqrt(glove_vecs.shape[1])
        with torch.no_grad():
            g = torch.tensor(glove_vecs, dtype=torch.float32) @ proj
            g = g / g.std() * 0.5
            for w, v in zip(glove_words, g):
                if w in tok.stoi:
                    self.emb.weight[tok.stoi[w]] = v
        self.pos = nn.Embedding(64, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.dim = d

    def forward(self, input_ids, attention_mask):
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)
        h = self.emb(input_ids) + self.pos(pos)[None]
        h = self.enc(h, src_key_padding_mask=attention_mask == 0)
        return self.norm(h)


# ================================================================ HF encoder
class HFEncoder(nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(name)
        self.dim = self.model.config.hidden_size

    def forward(self, input_ids, attention_mask, **kw):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, **kw).last_hidden_state


class HFTokenizer:
    def __init__(self, name):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)

    def batch(self, pairs, max_len=64):
        a, b = zip(*pairs)
        enc = self.tok(list(a), list(b), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}


# ================================================================ System One model
class SystemOne(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(encoder.dim, encoder.dim), nn.GELU(), nn.Linear(encoder.dim, 1))

    def forward(self, enc):
        h = self.encoder(**enc)
        m = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)  # mean pooling
        return self.head(pooled).squeeze(-1)


def question_text(q):
    return f"{q['state']} {q['question']}".strip()


def score_questions(model, tok, qs, device):
    """One parallel pass: every option of every question in the batch is scored together."""
    pairs, owner, slot = [], [], []
    for qi, q in enumerate(qs):
        for k, o in enumerate(q["options"]):
            pairs.append((question_text(q), o))
            owner.append(qi); slot.append(k)
    enc = {k: v.to(device) for k, v in tok.batch(pairs).items()}
    flat = model(enc)
    K = max(len(q["options"]) for q in qs)
    logits = torch.full((len(qs), K), float("-inf"), device=device, dtype=flat.dtype)
    logits[torch.tensor(owner, device=device), torch.tensor(slot, device=device)] = flat  # one scatter, not one op per option
    return logits


def targets(qs, logits):
    t = torch.zeros(logits.shape)  # built on the CPU, moved in one copy
    for qi, q in enumerate(qs):
        t[qi, :len(q["options"])] = torch.from_numpy(soft_target(q))
    return t.to(logits.device)


# ================================================================ calibration + metrics
def collect(model, tok, qs, device, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(qs), bs):
            chunk = qs[i:i + bs]
            lg = score_questions(model, tok, chunk, device).cpu()
            for q, row in zip(chunk, lg):
                out.append(row[:len(q["options"])].clone())
    return out


def fit_temperatures(logits, qs):
    temps = {}
    for t in TYPES:
        idx = [i for i, q in enumerate(qs) if q["type"] == t]
        if not idx:
            temps[t] = 1.0
            continue
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

        def nll():
            opt.zero_grad()
            loss = sum(F.cross_entropy((logits[i] / log_t.exp())[None], torch.tensor([qs[i]["answer"]]))
                       for i in idx) / len(idx)
            loss.backward()
            return loss
        opt.step(nll)
        temps[t] = float(log_t.detach().exp())
    return temps


def metrics(logits, qs, temps=None, bins=10):
    rows, spread = defaultdict(list), defaultdict(list)
    for lg, q in zip(logits, qs):
        T = temps.get(q["type"], 1.0) if temps else 1.0
        p = F.softmax(lg / T, -1).numpy()
        if q["answer"] is None:  # honest output is ~uniform: track how confident it is anyway
            spread[q["type"]].append((float(p.max()), 1 / len(p)))
            continue
        pred = int(p.argmax())
        rows[q["type"]].append((float(p.max()), pred == q["answer"], abs(pred - q["answer"]) <= 1,
                                -math.log(max(p[q["answer"]], 1e-9)), q["family"]))
    res = {}
    for t, r in rows.items():
        conf = np.array([x[0] for x in r]); corr = np.array([x[1] for x in r], float)
        edges = np.linspace(0, 1, bins + 1)
        ece, rel = 0.0, []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any():
                ece += m.mean() * abs(conf[m].mean() - corr[m].mean())
                rel.append([float(conf[m].mean()), float(corr[m].mean()), int(m.sum())])
        entry = {"n": len(r), "acc": float(corr.mean()), "ece": float(ece),
                 "nll": float(np.mean([x[3] for x in r])), "reliability": rel}
        if t == "score":
            entry["within_one"] = float(np.mean([x[2] for x in r]))
        fam = defaultdict(list)
        for x in r:
            fam[x[4]].append(x[1])
        entry["by_family"] = {f: round(float(np.mean(v)), 3) for f, v in fam.items()}
        res[t] = entry
    if spread:
        res["no_answer"] = {t: {"n": len(r), "mean_conf": float(np.mean([x[0] for x in r])),
                                "uniform": float(np.mean([x[1] for x in r]))} for t, r in spread.items()}
    return res


def print_metrics(name, m):
    for t in TYPES:
        if t in m:
            e = m[t]
            extra = f" within1 {e['within_one']:.2f}" if "within_one" in e else ""
            print(f"  {name:14s} {t:7s} n={e['n']:5d} acc {e['acc']:.3f} ece {e['ece']:.3f} nll {e['nll']:.3f}{extra}")
    for t, e in m.get("no_answer", {}).items():
        print(f"  {name:14s} {t:7s} n={e['n']:5d} no right answer: mean confidence {e['mean_conf']:.3f} (honest ~ {e['uniform']:.3f})")


# ================================================================ asking questions at runtime
def ask(model, tok, temps, state, question, options, qtype="choice", device="cpu"):
    q = {"state": state, "question": question, "options": options, "type": qtype}
    model.eval()
    with torch.no_grad():
        lg = score_questions(model, tok, [q], device)[0]
    p = F.softmax(lg / temps.get(qtype, 1.0), -1).tolist()
    return dict(zip(options, [round(x, 3) for x in p]))


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--questions", default="data/questions")
    ap.add_argument("--encoder", default="tiny")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # so `tail -f` on a redirected log shows progress live
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    train = load_split(os.path.join(args.questions, "train.jsonl"), args.max_train)
    evals = {s: load_split(os.path.join(args.questions, f"{s}.jsonl"))
             for s in ["val_words", "val_templates", "val_family", "val_unanswerable",
                       "val_llm", "val_llm_templates", "val_llm_unseen", "val_app"]
             if os.path.exists(os.path.join(args.questions, f"{s}.jsonl"))}

    if args.encoder == "tiny":
        vocab = [v["word"] for v in json.load(open(os.path.join(args.data, "vocab.json")))]
        glove = np.load(os.path.join(args.data, "embeddings.npy")).astype(np.float32)
        words = set(vocab)
        for q in train:  # question/rubric words (held-out wordings may contain unknown words: that's the test)
            words.update(WordTokenizer.split(question_text(q) + " " + " ".join(q["options"])))
        tok = WordTokenizer(words)
        encoder = TinyEncoder(tok, vocab, glove)
        lr = args.lr or 1e-3
    else:
        tok = HFTokenizer(args.encoder)
        encoder = HFEncoder(args.encoder)
        lr = args.lr or 3e-5
    model = SystemOne(encoder).to(device)
    print(f"device {device} | encoder {args.encoder} | params {sum(p.numel() for p in model.parameters())/1e6:.1f}M"
          f" | train {len(train)} questions")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train), args.batch):
            chunk = train[i:i + args.batch]
            logits = score_questions(model, tok, chunk, device)
            logp = F.log_softmax(logits, -1).masked_fill(torch.isinf(logits), 0.0)
            loss = -(targets(chunk, logits) * logp).sum(-1).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
            if step % 100 == 0:
                el = time.time() - t0
                print(f"  ep {ep+1} step {step}/{steps} loss {run:.3f} ({el:.0f}s, {step*args.batch/el:.0f} q/s,"
                      f" training eta {el/step*(steps-step)/60:.0f} min)")
        m = metrics(collect(model, tok, evals["val_words"], device), evals["val_words"])
        print(f"epoch {ep+1}:"); print_metrics("val_words", m)
        torch.save({"model": model.state_dict(), "encoder": args.encoder, "epoch": ep + 1,
                    "tok_itos": getattr(tok, "itos", None)}, os.path.join(args.out, "checkpoint.pt"))

    # ---- calibrate on val_words, then report every split before/after
    val_logits = collect(model, tok, evals["val_words"], device)
    temps = fit_temperatures(val_logits, evals["val_words"])
    print("temperatures:", {k: round(v, 2) for k, v in temps.items()})
    report = {"temperatures": temps, "splits": {}}
    for name, qs in evals.items():
        lg = val_logits if name == "val_words" else collect(model, tok, qs, device)
        raw, cal = metrics(lg, qs), metrics(lg, qs, temps)
        print(f"{name}:"); print_metrics("raw", raw); print_metrics("calibrated", cal)
        report["splits"][name] = {"raw": raw, "calibrated": cal}

    # ---- questions never seen in any template: this is the runtime-schema idea
    demos = [
        ("Chain: ocean -> wave", "Which word should the next key play?", ["surf", "tax", "shell", "invoice"], "choice"),
        ("Word: thunder", "Would this word sound right on a low, dark note?", ["no", "yes"], "noul"),
        ("Word: butterfly", "Would this word sound right on a low, dark note?", ["no", "yes"], "noul"),
        ("Word: rainbow", "How dreamlike is this word?",
         ["very ordinary", "ordinary", "in between", "dreamlike", "very dreamlike"], "score"),
    ]
    report["demos"] = []
    print("\nruntime questions (never trained on these wordings):")
    for d in demos:
        ans = ask(model, tok, temps, *d, device=device)
        report["demos"].append({"state": d[0], "question": d[1], "answer": ans})
        print(f"  {d[0]} | {d[1]}\n    {ans}")

    json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=2)
    torch.save({"model": model.state_dict(), "encoder": args.encoder, "temps": temps,
                "tok_itos": getattr(tok, "itos", None)}, os.path.join(args.out, "model.pt"))
    print(f"\nsaved to {args.out}/")


if __name__ == "__main__":
    main()
