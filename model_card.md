---
license: cc-by-nc-sa-4.0
language: en
library_name: onnxruntime
tags: [onnx, text-classification, calibration, browser, music, word-association, distillation]
base_model: sentence-transformers/all-MiniLM-L6-v2
---

# PT-1 System One

A tiny "System One" model for the **PT-1 semantic keyboard**: a browser instrument whose keys play words instead of
notes. Given a **state**, a **question** and a list of **options**, it scores every option in one parallel pass and
returns **calibrated probabilities**. No text generation.

```
state:    Chain: ocean -> wave
question: Which word should the next key play?
options:  surf, foam, tide, shell, harbor, ...      ->  surf 0.41, tide 0.22, foam 0.15, ...
```

- **23 MB** (int8 ONNX), runs entirely in the browser with onnxruntime-web; nothing leaves the player's device.
- **~55 ms** to score 29 options on one CPU thread (native onnxruntime, Apple M1); the app scores ahead of time so
  key presses feel instant.
- Question types: `choice` (pick one), `score` (pick a level on a rubric), `noul` (calibrated yes/no).
- Honest when unsure: trained on questions with no right answer, so off-topic questions get spread-out probability.

> Results below are for **v5** (`runs/minilm_v5_s0`, exported as `model.int8.onnx`), mean of 2 training seeds
> unless noted.

## How it works

Every option is encoded together with the state and question by a MiniLM-L6 cross-encoder
(`[CLS] state question [SEP] option [SEP]`), mean-pooled, and a small head gives one logit per option. A softmax over a
question's options, after dividing by a per-type temperature (`temps.json`), gives the answer distribution.

In the keyboard app the model answers the **contextual** questions (which word continues the chain, is the chain still
coherent). Fixed facts about single words (pitch, brightness, loudness, mood...) come from a lookup table of ratings
shipped alongside it (`word_ratings.json`), which is both more accurate and instant.

## Files

| file | what |
|---|---|
| `model.int8.onnx` | the model; inputs `input_ids`, `attention_mask`, `token_type_ids` (one row per option), output one logit per row |
| `tokenizer.json`, `tokenizer_config.json` | MiniLM WordPiece tokenizer; encode `(state + " " + question, option)` as a text pair, max 64 tokens |
| `temps.json` | per-type temperatures: divide logits by `temps[type]` before the softmax |
| `word_ratings.json` | the 6,132 playable words (evocative, suitable for a general audience; curated with Claude ratings) x 15 dimensions -- valence, arousal, dominance, concreteness, brightness, loudness, warmth, speed, weight, hardness, age, dreaminess, pitch, evocative, suitable -- integers 1-9 (`{"dims": [...], "words": {word: [...]}}`) |
| `word_vectors.bin`, `word_vectors.json` | ConceptNet Numberbatch vectors for the same words (float16, unit length): an option list for the next key = the last word's nearest neighbours |

## Usage (Python)

```python
import json, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer.json")
tok.enable_padding(); tok.enable_truncation(64)
sess = ort.InferenceSession("model.int8.onnx")
temps = json.load(open("temps.json"))["temps"]

def ask(state, question, options, qtype="choice"):
    enc = tok.encode_batch([(f"{state} {question}", o) for o in options])
    feeds = {name: np.array([getattr(e, attr) for e in enc], dtype=np.int64)
             for name, attr in [("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids")]}
    logits = sess.run(None, feeds)[0] / temps[qtype]
    p = np.exp(logits - logits.max()); p /= p.sum()
    return dict(zip(options, p.round(3)))

ask("Chain: ocean -> wave", "Which word should the next key play?", ["surf", "tax", "shell", "invoice"])
```

In the browser the same steps run with onnxruntime-web and a WordPiece tokenizer (e.g. the tokenizer from
transformers.js), in a Web Worker.

## Training

**Base:** `sentence-transformers/all-MiniLM-L6-v2` (22.7M parameters), fine-tuned 2 epochs, batch 32, lr 3e-5, AdamW
with one-cycle schedule, on an Apple M1 GPU (~50 min). Score questions use ordinal label smoothing; questions with
several good answers use graded targets; questions with no right answer use a uniform target. One temperature per
question type is fitted on held-out words.

**Data:** ~138k generated questions with checkable answers, across 40+ families:

- **Associations** (LWOW, LLM free associations): strongest associate, distant (two-hop) associate, chain
  continuation, odd one out, are-these-linked, and next word in the app's own format (16-29 related candidates,
  target weighted by association strength).
- **Word qualities** as rubric scores, comparisons (most / least) and yes/no: valence, arousal, dominance (Warriner et
  al. 2013), concreteness (Brysbaert et al. 2014), and brightness, loudness, warmth, speed, weight and dreaminess from
  **ratings generated with Claude** (Opus 5.5, all 8,000 words, ~$7 with the Batch API; r = 0.90 with human valence
  ratings and 0.91 with human concreteness, test-retest 0.95-0.98).
- **No-answer questions** (~4%): off-topic questions, unknowable yes/no questions, and questions missing the context
  they need. Target: spread evenly.
- ~35 hand-written wordings per original family and ~8 patterned ones per newer family; 4 (original) or 1
  (newer) held out per family for testing.

## Evaluation (v5, calibrated)

| split | what's new | choice | yes/no |
|---|---|---|---|
| unseen words | words never trained on | 86% | 93% |
| unseen wordings | 4 held-out phrasings per family | 76% | 89% |
| unseen family | "which word is most exciting?" -- never trained on | 60% (chance 25%), ECE 0.14 | |

**Keyboard eval** (`eval/keyboard_eval.jsonl`, 177 hand-written questions the app will actually ask):

| category | v5 |
|---|---|
| next word | 100% |
| next word, ambiguous senses ("key -> lock -> ?" with piano distractors) | 5/5 |
| chain coherence | 82% |
| timbre ("would this word suit a low, dark note?") -- wording never trained on | 73% |
| new rating scales (within one) | 92% |
| confidence on questions with no right answer (honest = 0.35) | 0.52 |

**App-realistic next word** (`tools/eval_app.py`): choosing among a held-out word's 29 nearest playable neighbours,
the model picks a word people actually associate next **65%** of the time (random: 11%; v4: 54%) and has one in its
top 3 83% of the time. Training on this exact format (graded targets over related candidates) cost some chain
coherence (89% -> 82%) and timbre wording (82% -> 73%); in the app, pitch and brightness come from the ratings table
instead, and coherence can be cross-checked geometrically.

Shrinking to int8 (per-channel dynamic quantization) keeps ~93% of answers identical to fp32 over 10k questions
(measured on v4) and stays within ~1-3 points of fp32 on every split.

## Limitations

- English only; tuned to single words and short chains, not sentences.
- Word qualities come from human and LLM ratings and carry their biases (e.g. arousal is noisy even among humans;
  LLM dominance ratings agree weakly with humans, r = 0.51).
- Unfamiliar or figurative question wordings ("most worked up", "puts you in the driver's seat") are much weaker
  than plain ones; the app should ask its questions in plain words.
- Probabilities are calibrated on familiar question types; on new kinds of questions the model is more confident than
  it should be, though far less than before the no-answer training.

## Licence and credits

Released for **non-commercial** use. Trained with:

- Warriner, Kuperman & Brysbaert (2013), valence/arousal/dominance norms -- CC BY-NC-ND 3.0 (training only; the
  ratings themselves are not redistributed)
- Brysbaert, Warriner & Kuperman (2014), concreteness norms -- research use
- LWOW (LLM World of Words) free associations -- CC BY 4.0
- GloVe (Pennington, Socher & Manning 2014) -- PDDL
- ConceptNet Numberbatch 17.06 (Speer et al.) -- CC BY-SA 4.0 (shipped vectors)
- wordfreq (Speer) -- MIT / CC BY-SA 4.0
- LDNOOBW word list (profanity filter) -- CC BY 4.0
- Base model all-MiniLM-L6-v2 -- Apache 2.0
- Word ratings generated with Claude (Anthropic)
