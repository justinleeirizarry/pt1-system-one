# PT-1 System One

A small model that answers questions about words. You give it a **state**, a **question** and a list of **options**,
and it scores every option at once, returning **calibrated probabilities** (an answer given 0.7 is right about 70% of
the time) instead of writing text. We call this a "System One" model: a quick judgement, not step-by-step reasoning.

```
state:    Chain: ocean -> wave
question: Which word should the next key play?
options:  carpet, tax, surf, invoice                  ->  surf, by a long way

state:    Word: stapler
question: How dreamlike is this word?
options:  very ordinary ... very dreamlike            ->  leans ordinary

state:    Word: ocean
question: What is the capital of France?
options:  water, salt, wave, blue                     ->  spread out: there's no right answer
```

The model is called **Toney Soprano** and is on Hugging Face at
[actuallywolverine/toney-soprano](https://huggingface.co/actuallywolverine/toney-soprano). It is 23 MB, scores 29
options in about 55 ms on one CPU thread, and runs entirely in the browser.

**Try it:**

- **Play it** on the [Semantic Keyboard](https://semantic-keyboard.justinleeirizarry.com), the best way in: a keyboard
  whose keys play words instead of notes, with the model picking each word as you play
  ([code](https://github.com/justinleeirizarry/semantic-keyboard)).
- **Ask it your own questions** in the [Ask about words](https://huggingface.co/spaces/actuallywolverine/ask-about-words) Space:
  type a state, a question and options, or start from an example.

It was built for the keyboard, which is why some of the training and evaluation below asks keyboard-shaped questions
("which word suits a low, dark note?"), but the model itself isn't tied to it.

## Highlights

- **Distilled from a large LLM.** Claude (Opus 5.5) rated ~20,000 words on 13 qualities (brightness, loudness, pitch,
  warmth, mood...) for about $20 with the Batch API, after a $1 pilot validated it against human ratings (r = 0.89
  for valence, 0.92 for concreteness). Those ratings became both training questions and a shipped lookup table.
- **Evaluated for reading, not memorising.** Held-out words, held-out question wordings, a whole held-out question
  family (to test composing skills), questions with no right answer (honesty), 177 hand-written questions the app
  will actually ask, and an app-realistic next-word test. Multiple seeds throughout.
- **Composes skills.** Never trained on "which word is most exciting?", it went from chance (28% for the first
  baseline) to 60% once it had learned to compare along many dimensions; never trained on "would this word suit a
  low, dark note?", it answers 73-82% correctly.
- **Honest when unsure.** Training on unanswerable questions cut its confidence on nonsense questions from 0.70 to
  0.52 (honest: 0.35) without hurting real answers.
- **Small and fast.** Per-channel int8 quantization: 91 -> 23 MB with 92.9% of answers unchanged on v5
  (`tools/int8_agreement.py`); the app scores ahead of each key press so play feels instant.

## Results

Shipped model: v5 (`runs/minilm_v5_s0`, bundle in `export/pt1-v5/`). Means of 2-3 training seeds. The first
column is the untuned base model with no training at all: cosine similarity between the state and question and each
option, highest wins (`tools/baseline_cosine.py`, keyboard eval only).

| | untuned MiniLM (cosine) | v1 baseline (MiniLM) | v4 (+ LLM-rated concepts) | v5 (+ app-format next word) |
|---|---|---|---|---|
| unseen words: choice / yes-no | -- | 86% / 94% | 85% / 93% | 86% / 93% |
| unseen wordings (4 per family): choice | -- | 77% | 75% | 76% |
| unseen family ("most exciting"): accuracy / ECE | -- | 46% / 0.26 | **60% / 0.12** | 60% / 0.14 |
| keyboard eval: next word / coherence | 90% / 50% | 97% / 90% | 100% / 89% | 100% / 82% |
| keyboard eval: timbre ("low, dark note") | 36% | 58% | **82%** | 73% |
| keyboard eval: new rating scales, within one | 59% | 66% | 88% | **92%** |
| confidence on no-answer questions (honest 0.35) | no probabilities | 0.70 | **0.52** | 0.52 |
| next word among 29 related playable words (random 11%) | -- | -- | 54% | **65%** |

v5 trades some coherence and timbre-wording accuracy for a much better pick on the app's main question; the app
takes pitch and brightness from the ratings table instead.

The original from-scratch baseline (1.4M parameters) reached 28% on the unseen family -- chance -- and had memorised
its question templates.

## Pipeline

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python prepare_data.py          # ~1 min: vocabulary, GloVe, ratings, associations -> data/
.venv/bin/python make_questions.py        # ~2 min: ~138k training questions + eval splits -> data/questions
caffeinate -i .venv/bin/python train.py --encoder sentence-transformers/all-MiniLM-L6-v2 \
    --epochs 2 --batch 32 --lr 3e-5 --out runs/minilm > runs_minilm.log 2>&1      # ~1 h on an M1
.venv/bin/python tools/export_onnx.py . runs/minilm                                 # fp32 + per-channel int8 ONNX
.venv/bin/python -c "import gensim.downloader; gensim.downloader.load('conceptnet-numberbatch-17-06-300')"  # or pass --vectors glove100 below
.venv/bin/python tools/export_app_bundle.py . runs/minilm --out export/minilm     # what the app ships
.venv/bin/python tools/export_directions.py . --bundle export/minilm          # + word positions on 5 named directions
```

The Claude word ratings are already in `data/llm_labels/`; `tools/llm_label.py` remakes them, which costs money and
needs `ANTHROPIC_API_KEY`. `train.py` writes `runs/<name>/report.json` and `model.pt`, and logs progress every 100
steps (`tail -f runs_minilm.log`). `caffeinate -i` keeps a Mac awake for the run.

## Evaluation

| split / tool | what's new | what it tells you |
|---|---|---|
| `val_words` | unseen words | ordinary generalisation; temperatures are fitted here |
| `val_templates` | 4 unseen wordings per family | does it read the question or memorise templates? |
| `val_family` | a whole unseen family (`compare_arousal`) | can it compose skills it learned separately? |
| `val_unanswerable` | questions with no right answer | is it honest when there's nothing to know? |
| `val_llm*` | LLM-rated dimensions; `_unseen`: age and hardness, never trained | new concepts and scales |
| `val_app` | next word among 16-29 related candidates | the app's own question |
| `tools/eval_keyboard.py` | 177 hand-written keyboard questions (`eval/keyboard_eval.jsonl`) | what the app actually needs |
| `tools/eval_app.py` | next word among a held-out word's 29 nearest playable neighbours | the app's real call |

## Tools

| script | does |
|---|---|
| `tools/evaluate.py . runs/<name> [...]` | re-scores runs on the current eval splits without retraining |
| `tools/eval_keyboard.py . runs/<name> [...]` | the keyboard eval, per category, with the most confident wrong answers |
| `tools/eval_app.py . runs/<name> [...]` | app-realistic next word |
| `tools/llm_label.py` | Claude word ratings: dry run, pilot, Batch API runs, word lists, chosen dimensions (costs money) |
| `tools/compare_embeddings.py .` | which embedding surfaces the most associated words as candidates |
| `tools/export_onnx.py . runs/<name>` | ONNX export; checks fidelity, accuracy and latency |
| `tools/quantize_variants.py . runs/<name>` | compares int8 variants and fp16: size, speed, agreement with fp32 |
| `tools/int8_agreement.py .` | the shipped v5 int8 model against fp32: same-answer rate per eval split |
| `tools/baseline_cosine.py` | untuned all-MiniLM-L6-v2 cosine baseline on the keyboard eval |
| `tools/export_app_bundle.py . runs/<name> --out export/<name>` | model, tokenizer, temperatures, word ratings and vectors for the app |
| `tools/calibrate_bands.py . export/<name>` | similarity of real associations in the shipped vectors: where the app's step-size bands come from |
| `tools/export_directions.py . --bundle export/<name>` | adds `word_directions.bin/.json` to a bundle: each word's position along brightness, warmth, energy, weight, mood (for the echo feature) |
| `tools/experiment_offsets*.py .` | can a melodic shape replay as a word-path shape? (1: raw vector arrows, no; 2: moves along named directions, yes; 3: tuning and motifs) |
| `tools/make_keyboard_eval.py` | regenerates `eval/keyboard_eval.jsonl` |
| `tools/bench.py`, `tools/diag_data.py`, `tools/diag_model.py` | training speed; data shortcuts; what a model really answers |

## Sources and licences

The published files are licensed per file (see `LICENSE` and the [model card](https://huggingface.co/actuallywolverine/toney-soprano)): the model,
temperatures and ratings under CC BY-NC 4.0 (training used the non-commercial Warriner norms), the word vectors under
CC BY-SA 4.0 as ConceptNet Numberbatch requires, the tokenizer under Apache 2.0. Never redistribute `data/props.npy`
(raw Warriner ratings). The shipped `word_ratings.json` contains only Claude ratings.

| source | used for | licence |
|---|---|---|
| Warriner et al. 2013 | valence, arousal, dominance (training) | CC BY-NC-ND 3.0 |
| Brysbaert et al. 2014 | concreteness, part of speech | released freely for research; no formal licence stated |
| LWOW (LLM free associations) | associations, chains, next word | CC BY 4.0 |
| GloVe (gensim-data mirror) | word vectors, candidates in training | PDDL |
| ConceptNet Numberbatch 17.06 | candidate vectors shipped with the app | CC BY-SA 4.0 |
| wordfreq | vocabulary | MIT / CC BY-SA 4.0 |
| LDNOOBW | profanity filter | CC BY 4.0 |
| all-MiniLM-L6-v2 | base model | Apache 2.0 |
| Claude (Anthropic) | generated word ratings | -- |
