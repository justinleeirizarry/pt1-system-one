"""Re-score a trained run on the current eval splits, without retraining (uses the run's saved temperatures).

Valid as long as the training set the run saw is unchanged (e.g. after adding held-out wordings).
Writes runs/<name>/report_rescored.json.

Usage: python tools/evaluate.py . runs/minilm_v1 [runs/other ...] [--questions data/questions]
"""
import argparse, json, os, sys
import numpy as np
import torch


def load_run(root, run, device="cpu"):
    """(model, tokenizer, temps) for a run saved by train.py, tiny or Hugging Face encoder."""
    sys.path.insert(0, root)
    from train import WordTokenizer, TinyEncoder, HFTokenizer, HFEncoder, SystemOne
    ck = torch.load(os.path.join(root, run, "model.pt"), map_location="cpu")
    if ck["encoder"] == "tiny":
        tok = WordTokenizer(ck["tok_itos"])
        vocab = [v["word"] for v in json.load(open(os.path.join(root, "data", "vocab.json")))]
        glove = np.load(os.path.join(root, "data", "embeddings.npy")).astype(np.float32)
        model = SystemOne(TinyEncoder(tok, vocab, glove))
    else:
        tok, model = HFTokenizer(ck["encoder"]), SystemOne(HFEncoder(ck["encoder"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), tok, ck["temps"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("runs", nargs="+")
    ap.add_argument("--questions", default="data/questions")
    a = ap.parse_args()
    sys.path.insert(0, a.root)
    from train import collect, metrics, load_split, print_metrics
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    evals = {s: load_split(os.path.join(a.root, a.questions, f"{s}.jsonl"))
             for s in ["val_words", "val_templates", "val_family", "val_unanswerable",
                       "val_llm", "val_llm_templates", "val_llm_unseen", "val_app"]
             if os.path.exists(os.path.join(a.root, a.questions, f"{s}.jsonl"))}
    for run in a.runs:
        model, tok, temps = load_run(a.root, run, device)
        report = {"temperatures": temps, "questions": a.questions, "splits": {}}
        print(f"== {run}")
        for name, qs in evals.items():
            m = metrics(collect(model, tok, qs, device), qs, temps)
            report["splits"][name] = {"calibrated": m}
            print(f"{name}:"); print_metrics("calibrated", m)
        json.dump(report, open(os.path.join(a.root, run, "report_rescored.json"), "w"), indent=2)
