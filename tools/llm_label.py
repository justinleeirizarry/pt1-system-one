"""Rate vocabulary words on the keyboard's dimensions with Claude -- pilot first.

Each request sends a list of words and asks for an integer 1-9 rating per dimension (structured JSON).
The pilot then measures what matters before a full run:
  * real cost, from the API's token counts (output includes the model's thinking)
  * agreement with the human ratings we already have (Warriner valence/arousal/dominance, Brysbaert
    concreteness) -- if these agree well, trust the new dimensions more
  * consistency: a subset is rated twice, in a different order and grouping

Words are plain English vocabulary (no personal or customer data).

Usage:
  python tools/llm_label.py --dry-run             # free: counts input tokens, estimates cost
  python tools/llm_label.py                       # pilot: 500 words + 100 re-rated (~$1)
  python tools/llm_label.py --submit              # full run: every word not yet rated, via the Batch API (half price)
  python tools/llm_label.py --collect             # wait for that batch, retry failures, write data/llm_labels/labels.json
  python tools/llm_label.py --submit --words-file W --tag T   # rate a word list (one per line) on every dimension
  python tools/llm_label.py --collect --tag T                 # -> data/llm_labels/T.json
Needs ANTHROPIC_API_KEY (or another credential the anthropic SDK resolves).
"""
import argparse, json, os, sys, time
import numpy as np

MODEL = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4.00, 20.00   # $ per 1M tokens for claude-opus-5-5 (cached 2026-10-06; check the pricing page)

# (name, what 1 means, what 9 means)
DIMS = [
    ("valence", "very unpleasant, negative", "very pleasant, positive"),
    ("arousal", "very calm, relaxed, sleepy", "very exciting, intense, stimulating"),
    ("dominance", "feeling controlled, weak, submissive", "feeling in control, powerful, dominant"),
    ("concreteness", "purely abstract, only an idea", "very concrete, directly experienced by the senses"),
    ("brightness", "very dark, gloomy", "very bright, luminous, radiant"),
    ("loudness", "very quiet, silent", "very loud, noisy"),
    ("warmth", "very cold, icy", "very warm, hot"),
    ("speed", "very slow, still", "very fast, rapid"),
    ("weight", "very light, weightless", "very heavy, massive"),
    ("hardness", "very soft, yielding", "very hard, rigid"),
    ("age", "very new, modern", "very old, ancient"),
    ("dreaminess", "very ordinary, mundane", "very dreamlike, magical, fantastical"),
    ("pitch", "very low-pitched: deep, rumbling, bass", "very high-pitched: shrill, tinkling, treble"),
]  # pitch was added after the 8,000-word run: labels.json has it only for words rated with --words-file
# rated only when asked for with --dims (curating the keyboard's playable vocabulary)
EXTRA_DIMS = [
    ("evocative", "dull, technical, bureaucratic or abstract jargon; nothing to picture, hear or feel",
     "vivid and evocative: strong imagery, sound, motion, texture or feeling; fun to hear from a playful music toy"),
    ("suitable", "unsuitable for a general public audience: sexual, crude, slurs, drugs, crime or graphic violence",
     "fine for a general public audience (sad, dark or scary words like grief, storm or ghost are fine)"),
]
VALIDATE = {"valence": 0, "arousal": 1, "dominance": 2, "concreteness": 3}   # column in data/props.npy

def build_prompt(dims):
    return ("You rate English words for a music app that maps words to sounds and moods. For each word, give an "
          "integer from 1 to 9 on every dimension below, for the word's most common everyday sense, as a typical "
          "native speaker would feel it. Use the full range. Sensory dimensions (brightness, loudness, warmth, speed, "
          "weight, hardness, age, pitch) apply to abstract words too: rate the quality the word evokes, and use 5 only when "
          "it evokes nothing either way.\n\nDimensions (1 = ..., 9 = ...):\n" +
          "\n".join(f"- {n}: 1 = {lo}; 9 = {hi}" for n, lo, hi in dims) +
          "\n\nReturn every word exactly once, spelled as given.")


def build_schema(dims):
    return {
    "type": "object",
    "properties": {"ratings": {"type": "array", "items": {
        "type": "object",
        "properties": {"word": {"type": "string"}, **{n: {"type": "integer"} for n, _, _ in dims}},
        "required": ["word"] + [n for n, _, _ in dims],
        "additionalProperties": False}}},
    "required": ["ratings"],
    "additionalProperties": False,
    }


SYSTEM, SCHEMA = build_prompt(DIMS), build_schema(DIMS)


def request(words):
    return dict(model=MODEL, max_tokens=16000, system=SYSTEM,
                messages=[{"role": "user", "content": "Rate these words:\n" + "\n".join(words)}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}})


def rate(client, words):
    """One call; returns ({word: {dim: int}}, usage). Fallback on refusal is enabled server-side.
    Streamed: the model thinks before answering, and a silent non-streaming connection can be dropped mid-request."""
    with client.beta.messages.stream(**request(words), betas=["server-side-fallback-2026-07-01"],
                                     fallbacks="default") as stream:
        r = stream.get_final_message()
    if r.stop_reason == "refusal":
        raise RuntimeError(f"refused: {r.stop_details}")
    if r.stop_reason == "max_tokens":
        raise RuntimeError("hit max_tokens; use smaller batches")
    data = json.loads(next(b.text for b in r.content if b.type == "text"))
    out = {}
    for row in data["ratings"]:
        if row["word"] in words:
            out[row["word"]] = {n: int(np.clip(row[n], 1, 9)) for n, _, _ in DIMS}
    return out, r.usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n", type=int, default=500, help="words to rate")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--repeat", type=int, default=100, help="words rated a second time, reshuffled, for consistency")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/llm_labels/pilot.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--submit", action="store_true", help="full run: submit all unrated words as one batch")
    ap.add_argument("--collect", action="store_true", help="full run: wait for the batch and write labels.json")
    ap.add_argument("--words-file", help="with --submit: rate these words (one per line) instead of the vocabulary")
    ap.add_argument("--tag", default=None, help="name for a --words-file run's state and output files")
    ap.add_argument("--dims", default=None, help="comma-separated subset of dimensions (incl. evocative, suitable)")
    a = ap.parse_args()
    if a.dims:  # rate only these; the prompt and schema are rebuilt for them
        global DIMS, SYSTEM, SCHEMA
        pool = {d[0]: d for d in DIMS + EXTRA_DIMS}
        DIMS = [pool[n] for n in a.dims.split(",")]
        SYSTEM, SCHEMA = build_prompt(DIMS), build_schema(DIMS)
    if a.submit or a.collect:
        return full_run(a)
    rng = np.random.default_rng(a.seed)
    vocab = [v["word"] for v in json.load(open(os.path.join(a.root, "data", "vocab.json")))]
    props = np.load(os.path.join(a.root, "data", "props.npy"))
    mask = np.load(os.path.join(a.root, "data", "props_mask.npy"))
    # pilot words: ones with human valence/arousal/dominance ratings, so every dimension can be validated
    pick = rng.choice(np.flatnonzero(mask[:, :3].all(1)), a.n, replace=False)
    words = [vocab[i] for i in pick]
    again = list(rng.choice(words, a.repeat, replace=False))
    chunks = [words[i:i + a.batch_size] for i in range(0, len(words), a.batch_size)]
    chunks += [again[i:i + a.batch_size] for i in range(0, len(again), a.batch_size)]

    import anthropic
    client = anthropic.Anthropic()
    if a.dry_run:
        n_in = client.messages.count_tokens(model=MODEL, system=SYSTEM, messages=request(chunks[0])["messages"]).input_tokens
        out_guess = a.batch_size * (len(DIMS) * 5 + 8)          # JSON per word; thinking comes on top
        total = len(chunks) * (n_in * PRICE_IN + out_guess * PRICE_OUT) / 1e6
        print(f"{len(chunks)} requests | input {n_in} tokens each (counted) | output ~{out_guess} each before thinking")
        print(f"estimated cost ~${total:.2f} before thinking tokens (thinking at low effort may add 0.5-2x the output)")
        return

    first, second, tin, tout = {}, {}, 0, 0
    t0 = time.time()
    for k, ch in enumerate(chunks):
        got, u = rate(client, ch)
        (first if k < len(chunks) - len(again) // a.batch_size else second).update(got)
        tin += u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
        tout += u.output_tokens
        print(f"  request {k+1}/{len(chunks)}: {len(got)}/{len(ch)} words, in {u.input_tokens} out {u.output_tokens} tokens"
              f" ({time.time()-t0:.0f}s)", flush=True)
    cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    missing = [w for w in words if w not in first]

    # agreement with human ratings, and with itself
    report = {"model": MODEL, "words": len(first), "missing": missing, "input_tokens": tin, "output_tokens": tout,
              "cost_usd": cost, "cost_per_word_usd": cost / max(1, len(first) + len(second)),
              "human_agreement_r": {}, "retest_r": {}}
    idx = {w: i for i, w in enumerate(vocab)}
    for dim, col in VALIDATE.items():
        ws = [w for w in first if mask[idx[w], col]]
        report["human_agreement_r"][dim] = float(np.corrcoef([first[w][dim] for w in ws], [props[idx[w], col] for w in ws])[0, 1])
    for n, _, _ in DIMS if second else []:
        ws = [w for w in second if w in first]
        report["retest_r"][n] = float(np.corrcoef([first[w][n] for w in ws], [second[w][n] for w in ws])[0, 1])

    os.makedirs(os.path.dirname(os.path.join(a.root, a.out)), exist_ok=True)
    json.dump({"report": report, "ratings": first, "repeat_ratings": second, "dims": DIMS, "system": SYSTEM},
              open(os.path.join(a.root, a.out), "w"), indent=1)
    print(f"\n{len(first)} words rated ({len(missing)} missing), {tin} input + {tout} output tokens -> ${cost:.2f}"
          f" (${report['cost_per_word_usd']*8000:.2f} projected for 8,000 words, before the 50% batch discount)")
    print("agreement with human ratings (r):", {k: round(v, 2) for k, v in report["human_agreement_r"].items()})
    print("consistency, rated twice (r):    ", {k: round(v, 2) for k, v in report["retest_r"].items()})
    print(f"saved to {a.out}")


# ---------------------------------------------------------------- full run (Batch API)
def full_run(a):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()
    d = os.path.join(a.root, "data", "llm_labels")
    state_path = os.path.join(d, f"{a.tag}_batch.json" if a.tag else "full_batch.json")
    labels_path = os.path.join(d, f"{a.tag}.json" if a.tag else "labels.json")
    if a.tag:  # a word-list run: no vocabulary, nothing reused
        vocab = json.load(open(state_path))["words"] if a.collect else \
            sorted({l.strip().lower() for l in open(a.words_file) if l.strip()})
        pilot = {}
    else:
        vocab = [v["word"] for v in json.load(open(os.path.join(a.root, "data", "vocab.json")))]
        pilot = json.load(open(os.path.join(d, "pilot.json")))["ratings"]

    if a.submit:
        assert not os.path.exists(state_path), f"{state_path} exists: a batch was already submitted (use --collect)"
        todo = [w for w in vocab if w not in pilot]
        chunks = {f"chunk-{k:04d}": todo[i:i + a.batch_size] for k, i in enumerate(range(0, len(todo), a.batch_size))}
        batch = client.messages.batches.create(requests=[
            Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**request(ws))) for cid, ws in chunks.items()])
        json.dump({"batch_id": batch.id, "chunks": chunks, "words": vocab}, open(state_path, "w"))
        print(f"submitted batch {batch.id}: {len(chunks)} requests, {len(todo)} words ({len(pilot)} reused from the pilot)")
        return

    state = json.load(open(state_path))
    while (b := client.messages.batches.retrieve(state["batch_id"])).processing_status != "ended":
        c = b.request_counts
        print(f"  {b.processing_status}: {c.succeeded} done, {c.processing} processing", flush=True)
        time.sleep(60)
    ratings, failed, tin, tout = dict(pilot), [], 0, 0
    for res in client.messages.batches.results(state["batch_id"]):
        ws = state["chunks"][res.custom_id]
        if res.result.type != "succeeded" or res.result.message.stop_reason in ("refusal", "max_tokens"):
            failed.append(res.custom_id); continue
        msg = res.result.message
        tin += msg.usage.input_tokens; tout += msg.usage.output_tokens
        data = json.loads(next(b.text for b in msg.content if b.type == "text"))
        for row in data["ratings"]:
            if row["word"] in ws:
                ratings[row["word"]] = {n: int(np.clip(row[n], 1, 9)) for n, _, _ in DIMS}
    cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 / 2   # batch: half price
    # failed requests and words the model skipped: retry individually (streamed, with refusal fallback)
    retry = [w for cid in failed for w in state["chunks"][cid]]
    retry += [w for ws in state["chunks"].values() for w in ws if w not in ratings and w not in retry]
    for i in range(0, len(retry), a.batch_size):
        got, u = rate(client, retry[i:i + a.batch_size])
        ratings.update(got)
        cost += (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6
    missing = [w for w in vocab if w not in ratings]
    json.dump({"dims": DIMS, "model": MODEL, "ratings": ratings}, open(labels_path, "w"))
    print(f"batch {state['batch_id']}: {len(failed)} failed requests, {len(retry)} words retried directly")
    print(f"{len(ratings)}/{len(vocab)} words rated ({len(missing)} missing: {missing[:10]}) -> ${cost:.2f} for this run")
    print(f"saved to {labels_path}")


if __name__ == "__main__":
    main()
