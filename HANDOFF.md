# Handoff: PT-1 System One model, next training round

> **2026-11-08:** model work is done for now (shipped v5, bundle `export/pt1-v5/`). App work continues in
> `~/Developer/semantic-keyboard` -- start with `~/Developer/semantic-keyboard/HANDOFF.md`. This file remains the lab notebook.

You are picking up a small ML project. Read this file, then README.md, then start on the tasks below.
Work in this folder. Ask the user before anything that costs money (cloud GPUs) or takes more than ~1 hour.

## The goal

Learn how "System One" models work by building one. These are models like TypeSafe's Jev and the open
Laya: given a **state**, a **question** and a list of **options**, they score every option in one
parallel forward pass and return **calibrated probabilities**. No text generation. Question types:
`choice` (pick one), `score` (pick a level on a rubric), `noul` (calibrated yes/no).

The playground is the user's web app: a CSS drawing of a Casio PT-1 keyboard (29 keys) that plays
words instead of notes. Eventually the keyboard will ask the model questions at runtime, e.g.
"which of these words should this key play next?" or "is this word chain still coherent?".
The finished model should be small enough to run in a browser (ONNX, int8).

## Where things stand

Files in this folder:
- `prepare_data.py` builds an 8,000-word vocabulary with GloVe embeddings, valence/arousal/concreteness
  ratings, and "near" (direct) and "far" (two-hop) word associations. Fetches all sources itself. ~1 min.
- `make_questions.py` turns that into 72k training questions across 12 families with checkable
  answers, plus 3 eval splits. ~1 min.
- `train.py` trains, fits a temperature per question type on `val_words`, reports accuracy and
  expected calibration error (ECE) per split, and asks a few never-seen demo questions.
  Supports `--encoder tiny` (from scratch) or any Hugging Face encoder name.
- `report_tiny_v2.json` is the baseline result. `samples.txt`, `stats.json` are data sanity checks.

The `data/` and `runs/` folders were NOT kept: regenerate them with the first two scripts.

### Progress (2026-11-07)

Tasks 1 and 2 are done; task 3 is ready to run (the user wants to start it themselves).

- **Set up.** `.venv/` holds the environment; MiniLM is in the local Hugging Face cache. Data reproduced
  (5 of ~795k candidate pairs differ from the original, likely an upstream list change).
- **Diagnostics on the v2 baseline** (`tools/`): `odd_one_out` scored each option without seeing the
  others, so it could only use shortcuts (a one-word-at-a-time linear scorer gets 45%, the model 59%).
  On `val_family` the model picked the most *positive* word 61% of the time vs the most exciting 32%.
  `score_arousal` collapsed to one answer ("calm") for nearly every word.
- **Question fixes (v3)** in `make_questions.py`: `odd_one_out` lists the group in the state; new trained
  families `compare_valence_low`, `compare_concrete`, `compare_concrete_low`, `compare_dominance`,
  `noul_arousal` (yes/no, word in the state; none compare on arousal); rubric levels sampled with
  sqrt(count) weights so the majority level no longer dominates.
- **Tiny model, v2 -> v3 questions** (calibrated, one seed): `val_family` 32% -> 36%, ECE 0.48 -> 0.32;
  `odd_one_out` on unseen wordings 13% -> 56%; `noul_arousal` 85%. Still picks the most positive word
  59% of the time on `val_family`, and fails held-out wordings that contain words it never saw
  (its tokenizer maps them to [UNK]) -- which is what MiniLM is for.
- **Paraphrases (v4, now `data/questions`)**: `EXTRA` adds ~30 wordings per family (574 trained wordings
  in total), checked for: no duplicates, no held-out wording or its key phrases, no arousal comparison,
  no demo question. `LEVEL_VARIANTS` gives alternative rubric labels, used for half the training
  score questions; eval always uses `LEVELS`.
- **Speed.** `score_questions` scatters logits in one op: 319 -> 292 ms/step for MiniLM (v3 questions);
  ~357 ms/step on the longer v4 questions, i.e. ~35-40 min for 2 epochs. bf16 autocast was *slower* on
  mps (415 ms) and was not kept. Batch 64 gives the same throughput, so the GPU is compute-bound.
- Single-seed differences on `val_templates` are large (score accuracy 19% vs 40% across two identical
  v2 runs): compare configurations over 2-3 seeds before drawing conclusions.
- Known: `train.py` raises ZeroDivisionError in OneCycleLR for very short runs (~10 steps); pre-existing.

**Tasks 3-5 done.** MiniLM, v4 questions, 2 epochs, seeds 0/1/2 (`runs/minilm_v1`, `_s1`, `_s2`), calibrated,
mean ± sd over seeds:

| split | choice | score (exact) | yes/no |
|---|---|---|---|
| val_words | 85.9% ± 0.2 | 60.8% ± 0.6 | 93.5% ± 0.2 |
| val_templates | 84.0% ± 0.8 | 59.0% ± 0.9 | 91.1% ± 3.8 |
| val_family | 56.9% ± 2.5 (chance 25%), ECE 0.18 ± 0.02 | | |

- Reads questions: val_templates within ~2 points of val_words (target was within 10). The yes/no spread is
  one seed reading the single held-out `noul_pleasant` wording badly (70% vs 93%): with one held-out
  wording per family, val_templates is fragile; consider holding out 3-5 per family.
- val_family well above chance and tracks arousal (picks highest arousal 54-59% vs highest valence 44-52%),
  but ECE 0.16-0.20 misses the 0.15 target: confident and wrong (~97% confidence bin is ~74% right).
- Weak spots: `score_arousal` (~50-62%, never predicts the extreme levels), `assoc_far` (~57%).
- Tiny on the same questions (`runs/tiny_v4`): val_family 43%, ECE 0.15, but val_words drops to 59/38/70.
- **Export** (`tools/export_onnx.py`, output in `runs/minilm_v1/onnx/`): int8 is 23 MB (fp32 91 MB); ONNX fp32
  matches PyTorch to 1e-5; int8 costs ~1-2 points of accuracy. 29 options on M1 CPU with native
  onnxruntime: int8 56 ms on 1 thread, 19 ms on 4 threads. Not yet measured in a browser
  (onnxruntime-web/wasm, likely slower).
- **4 held-out wordings per family** (`HELDOUT_MORE`, `N_HELD` in `make_questions.py`; 6 for `compare_arousal`).
  Training set is byte-identical, so the seeds were re-scored with `tools/evaluate.py`
  (`report_rescored.json`; the 1-held-out splits are kept in `data/questions_v4_1heldout/`). Mean of 3 seeds:
  val_templates 76.7 / 55.6 / 89.1 (choice / score / yes-no; sd < 1 point now) vs val_words 85.9 / 60.8 / 93.5;
  val_family 46.3% ± 3.3, ECE 0.26. Plain concept words work ("most exciting" 70%), figurative or negated
  ones don't ("most worked up" 29%, "least calm" 36%, "in the driver's seat" 23%), and confidence stays
  ~0.73 either way.
- **Keyboard eval** (`eval/keyboard_eval.jsonl`, `tools/eval_keyboard.py`), MiniLM over 3 seeds: next word
  95-100% (hard, sense-ambiguous ones 5/5), chain coherence 94-100%; timbre ("low, dark note") 55-64%
  (chance 50%) at ~0.85 confidence; unseen rubrics (dreamlike, loud, warm, fast, bright) 50-60% exact;
  key mapping 50-62%; questions with no good answer get 0.67-0.74 confidence where ~0.35 would be honest.
- **No-answer training (v2, `runs/minilm_v2_s0`, `_s1`)**: 8,000 questions with `answer: None` (uniform target;
  `no_answer()` in `make_questions.py`, kinds off-topic choice, off-topic yes/no, missing state, mismatched
  rubric), plus `val_unanswerable`. Answerable splits byte-identical to v1. Over 2 seeds vs v1:
  confidence on held-out no-answer questions choice 0.59 -> 0.34-0.35 (honest 0.23), yes/no 0.88 -> 0.56 (0.50),
  score 0.55 -> 0.47-0.50 (0.20); keyboard-eval no-answer questions 0.67-0.74 -> 0.48-0.53 (0.35).
  Familiar accuracy, next word (95-100%) and coherence unchanged. Not robust: val_family (51%/ECE 0.16 on
  seed 0, 46%/0.26 on seed 1) and confidence-as-signal on hard keyboard questions (AUROC 0.81 on seed 0,
  0.65 on seed 1 and all v1 seeds). Cost: unseen keyboard rubrics within-one 65-70% -> 45-55%: the
  mismatched-rubric kind teaches "unfamiliar labels -> spread", and with only 3 trained scales the model
  can't tell a mismatch from a new scale that fits. Next: drop that kind.
- **v3 = v2 without the mismatched-rubric kind** in training (`NA_TRAIN_KINDS`; still evaluated). `runs/minilm_v3_s0`,
  `_s1`. Keyboard eval enlarged to 177 questions (`tools/make_keyboard_eval.py`; 64 new-rubric over 8 scales,
  48 coherence) and every run re-scored. Mean over seeds, v1 / v2 / v3: next word 97 / 95 / 95%,
  coherence 90 / 89 / 88%, new rubrics within-one 66 / 52 / 62% (exact 44 / 27 / 34%), timbre 58 / 52 / 57%,
  keyboard no-answer confidence 0.70 / 0.51 / 0.54 (honest 0.35); held-out no-answer choice 0.60 / 0.35 / 0.35,
  yes/no 0.89 / 0.56 / 0.58. Answerable val splits equal across versions.
- **Best model so far: `runs/minilm_v3_s0`** (seed picked on val splits, not the keyboard eval). Exported to
  `runs/minilm_v3_s0/onnx/` (int8 23 MB, 55 ms for 29 options on one M1 thread); int8 keeps the honesty
  (no-answer confidence 0.36 / 0.59 / 0.53) and keyboard next word 95%, coherence 88%. Remaining trade-off vs v1:
  ~4 points within-one (10 exact) on unseen rubrics for much more honest confidence.
- **LLM labels** (`tools/llm_label.py`, user-approved spend): Claude Opus 5.5 (low effort, structured JSON) rated all
  8,000 words 1-9 on 12 dimensions -> `data/llm_labels/labels.json`. Pilot (500 words, $1.11) then Batch API
  ($6.96); requests must be streamed (non-streaming calls were dropped mid-request on this network). Agreement
  with human ratings: valence r 0.90, arousal 0.69, dominance 0.51, concreteness 0.91; re-rating consistency
  0.95-0.98 on every dimension.
- **v4 questions**: `make_questions.py` adds 24 `llm_*` families (score / most / least / yes-no for brightness,
  loudness, warmth, speed, weight, dreaminess; 1,000 each; own rng) plus splits `val_llm`, `val_llm_templates`
  and `val_llm_unseen` (age and hardness, never trained). Keyboard-eval questions are excluded from training.
  All earlier splits byte-identical. Old question sets kept as `data/questions_v2` ... `_v7`.
- **v4 results** (`runs/minilm_v4_s0`, `_s1`), mean of 2 seeds vs v3: val_family 45% -> **60%**, ECE 0.23 -> **0.12**
  (both seeds < 0.15: target met); keyboard timbre 57% -> **82%** (never trained on timbre wording),
  new scales exact 34% -> 70%, within-one 62% -> 88% (the two scales never trained, soft/hard and old/new, also
  rose: within-one 62% -> 88% on seed 0); never-trained age/hardness splits choice 29% -> 40%, yes/no 56% -> 64%;
  next word 100%, coherence 89%; familiar splits and honesty unchanged. Weak: held-out wordings of the new
  compare families (41%); pitch wording ("high, bright note", "lowest key") still flips.
- **Best model: `runs/minilm_v4_s0`** (seed picked on val splits). ONNX in `runs/minilm_v4_s0/onnx/`: int8 23 MB,
  55 ms / 29 options / 1 thread. **int8 is now per-channel** (`tools/export_onnx.py` default): 92.6% of answers match
  fp32 over 10k questions (plain int8: 86.5%), within ~1 point of fp32 on every split (val_family 62% vs 63%),
  same 23 MB and speed. Compared in `tools/quantize_variants.py` / `onnx/quantize_report.json`: keeping the last
  layer or the embeddings in fp32 adds size for no gain; fp16 matches fp32 exactly but is slower than fp32 on CPU.
  Ship `onnx/model.int8.onnx` + `tokenizer.json` + `temps.json`; the `model.<variant>.onnx` files are experiments.
- **Licensing decided (2026-11-08)**: the user's app is a personal project, published free and non-commercially, so
  training on Warriner (CC BY-NC-ND) is acceptable and the licence-clean rebuild is dropped. Credit the datasets in
  the app, publish only the `onnx/` export (never `props.npy`), and revisit if it ever becomes commercial.
- **App direction (2026-11-08)**: players only play the keys; the app asks a fixed set of questions written by the
  developer. The first demo (website `app/(keyboard)/keyboard`, word banks) is not reused. Split of work:
  per-word facts (brightness, loudness, pitch, mood...) come from a lookup table of Claude ratings; the model answers
  contextual questions (next word given the chain, coherence). `tools/export_app_bundle.py` -> `export/pt1-v4/`
  (model.int8.onnx 23 MB, tokenizer, temps, word_ratings.json: 8,364 words x 13 dims; pitch rated for 1,164 words,
  `data/llm_labels/app_words.json`, $1.16). Pitch from the table answers the keyboard eval's pitch questions 26/26
  (timbre 22/22, lowest/highest key 4/4), where the model got 82-91% / ~62%.
- **App-realistic next word** (`tools/eval_app.py`, 29 GloVe-neighbour candidates, held-out cues): v1 / v3 / v4 pick
  an associated word 60 / 60 / 58% (random 16%), one in the top 3 87%. Confidence is uninformative here (0.30 when
  right and when wrong): training only ever pitted one good word against unrelated distractors.
- **Playable vocabulary (in progress)**: the keyboard should play ~2,500-3,500 evocative, public-safe nouns, verbs and
  adjectives, balanced across pitch. Free shortlist from the 8,000 (`data/llm_labels/shortlist.txt`, 5,842 words:
  N/V/Adj, concrete or strongly rated on a felt dimension), then Claude rates `evocative`, `suitable` and `pitch`
  (`--tag playable --dims evocative,suitable,pitch`, ~$2.20), top ~3,000 kept after a hand review.
- **Agent testing (after the app prototype)**: drive the real app with Playwright (keys, sliders, displayed words,
  screenshots) plus a debug hook such as `window.__pt1.lastDecision` exposing chain, candidates, probabilities and
  table values, so an agent can judge both which word was played and why.
- **Playable vocabulary (done)**: 8,000-word shortlist (5,842) rated evocative/suitable/pitch ($1.76) gave only 1,901
  keepers (poetic words like ember, dusk, shimmer are not among the 8,000 most frequent), so 12,718 more
  N/V/Adj words from the 60k most frequent were rated ($3.95) and the 4,322 new keepers got full ratings ($4.05).
  `data/playable.txt`: **6,132 words** with evocative >= 6 and suitable >= 7 (91 words at suitable = 6, e.g. corpse,
  stillborn, ecstasy, were dropped; listed in `data/llm_labels/review_suitable6.txt`). Pitch: 1,017 low, 1,283 high.
  Running total of API spend ~$20 (Console > Usage is authoritative).
- **Candidate embeddings** (`tools/compare_embeddings.py`, cached in ~/gensim-data): share of a held-out cue's
  associates among its 29 nearest playable words: GloVe-100 26.0%, GloVe-300 28.2%, fastText 27.2%,
  word2vec 19.8%, **ConceptNet Numberbatch 29.2%** (86% of cues get at least one, vs 80.5%). The bundle's
  `word_vectors.bin` now defaults to Numberbatch (CC BY-SA 4.0: credit it).
- **v5 training (running)**: v4 questions + 6,000 `app_next_word` questions (`app_next_splits`: chain, 16-29
  GloVe-neighbour candidates from the playable pool, graded target by association strength; `target` field in
  `soft_target`), new split `val_app`. All earlier splits byte-identical.
- **v5 results** (`runs/minilm_v5_s0`, `_s1`), mean of 2 seeds vs v4: app next word (29 playable neighbours, random
  11%) **54% -> 65%** (both seeds), top-3 79% -> 83%, confidence now slightly separates good from bad picks
  (0.29 vs 0.23); new scales within-one 88% -> 92%; unseen family 60% (ECE 0.12 -> 0.14); familiar splits and
  honesty unchanged. Regressions: keyboard coherence 89% -> 82% (both seeds), timbre 82% -> 73%.
- **Shipped: v5 seed 0**, bundle `export/pt1-v5/` (27.8 MB: int8 model 23.2 MB, ratings 6,132 words x 15 dims,
  Numberbatch vectors 3.7 MB). int8 val_family 63% -> 60%. Docs: `model_card.md` (HF page), `README.md` (public),
  `APP_PLAN.md` (app design: relational mode, meaning as geometry, staging).
- If coherence matters in play: add near-miss coherence questions (chains that drift to related-but-off-theme
  words) and retrain, or cross-check coherence geometrically in the app (spread of recent word vectors).
- Proposed next: off-topic /
  unanswerable training questions against confident-wrong answers (needs the user's OK); an in-browser
  latency test; resolve the Warriner (CC BY-NC-ND) licence question before shipping weights.

### Baseline (tiny 1.4M-param from-scratch encoder, 3 epochs, CPU, calibrated)

| split | what's new | choice | score (exact / within 1) | yes/no |
|---|---|---|---|---|
| val_words | unseen words | 65% | 58% / 95% | 84% |
| val_templates | unseen question wordings | 49% | 19% / 71% | 70% |
| val_family | unseen question type ("which is most exciting?") | 28% (chance 25%), ECE 0.45 | | |

Reading: it's a good classifier with honest confidence on familiar questions, but it memorised question
templates instead of reading them, and it is confidently wrong on the unseen family. Calibration fitted on
familiar questions does not transfer to unfamiliar ones.

## Tasks, in order

1. **Set up and reproduce.** `pip install wordfreq numpy scipy torch transformers`, then run
   `python prepare_data.py` and `python make_questions.py`. Check `data/questions/examples.txt` looks sane.

2. **Expand question paraphrases.** In `make_questions.py`, the `T` dict has only 3 trained wordings per
   family (the last one in each list is held out for `val_templates`). Write 30-50 varied paraphrases
   per family by hand-writing them into the file (keep the held-out wording and the held-out family
   `compare_arousal` untouched, and never put an arousal-comparison wording in training). Do the same for
   the rubric level labels in `LEVELS` if you can do it without breaking the answer mapping.

3. **Run the pretrained encoder.** This is the main experiment (commands and monitoring in README.md):
   `.venv/bin/python train.py --encoder sentence-transformers/all-MiniLM-L6-v2 --epochs 2 --batch 32 --lr 3e-5 --out runs/minilm_v1`
   Use a GPU or Apple Silicon (`mps`) if available; the script picks the device automatically.
   Also rerun the tiny baseline on the new questions for a fair comparison:
   `.venv/bin/python train.py --encoder tiny --epochs 3 --out runs/tiny_v4`.
   `train.py` saves a checkpoint each epoch; long runs can be stopped and inspected.
   Afterwards run `tools/diag_model.py . runs/minilm_v1` to see what it answers on `val_family`.

4. **Compare and report.** Make a table like the one above for each run, plus the demo-question outputs.
   The numbers that matter most are `val_templates` and `val_family` (accuracy and calibrated ECE),
   because they measure whether it reads the question. Success looks like: val_family clearly above
   chance with ECE under ~0.15, and val_templates within ~10 points of val_words.

5. **Only if 3-4 go well:** export to ONNX, quantize to int8, and check size and per-call latency
   on CPU. Target: a single question with 29 options scored in well under 100 ms.

Stop and report to the user after task 4.

## Things to know

- **Licensing.** `props.npy` contains Warriner valence/arousal scores (CC BY-NC-ND): use for training
  only, never ship it in the app. LWOW associations are CC BY 4.0, GloVe is public domain. See README.
- `train.py` uses mean pooling over a cross-encoded (question, option) pair and a softmax across the
  options of each question. Score questions use ordinal label smoothing.
- If accuracy on the unseen family stays near chance even with MiniLM, the likely next idea is mixing
  in a few deliberately off-topic or unanswerable questions so the model learns to spread probability
  when unsure; ask the user before going down that path.
