# PT-1 keyboard app: build plan

A standalone browser instrument (not part of the personal website): 30 keys (C4-E6) that play **words**. Everything
runs in the player's browser; there is no server and no API key. Built as a portfolio piece, so the engineering is
meant to be visible.

## The idea: meaning is a geometry

Meaning isn't in single words or single notes; it's in the **shape** formed by the directions between them. A melody is
a shape of intervals, recognisable in any key; a word path is a shape of steps through meaning space (the
king : queen :: man : woman parallelogram). The PT-1 makes the two shapes correspond: **the shape of what you play
becomes the shape of the word path**, and transposing a motif replays the same shape from a different word.
(The companion blog post makes the argument; the app is the playable version.)

The model never hears audio. Words and notes meet through qualities people feel in both (cross-modal
correspondences: high = bright, light, small; low = dark, heavy, big) and through geometry in a word-vector space.

## What happens on a key press (relational mode)

1. **The step.** The interval from the previous key sets the step: its **size** sets how far the next word may be
   from the last (unison/small step = close association, leap = distant one), its **direction** sets the drift
   along the table's axes (up = brighter / lighter / higher-pitched, down = darker / heavier / lower).
2. **Candidates.** Playable words (6,132, `word_vectors.bin`, ConceptNet Numberbatch) whose distance from the last
   word matches the step size and whose ratings move the right way, minus recent words and shared stems.
3. **Model.** "Which word should the next key play?" over those candidates, with the chain as state -> a probability
   per candidate ("makes sense as the next step").
4. **Play.** Show the word and play the note (Web Audio). Every few notes, "Is this chain still coherent?" (model,
   ~82%), cross-checked by geometry (how spread out the recent words' vectors are); if not, drift back to an
   anchor word or start a fresh theme.

**Shapes -> shapes (stage 3).** When the player repeats a motif from a new note (in any key), replay the same shape of
**moves** from the current word. A move is a step's change along **5 named directions** learned from the ratings:
brightness, warmth, energy (arousal), weight, mood (valence). Candidates are neighbours at the step's distance whose
move best matches the remembered one; the model picks the one that still continues the chain.

Why named directions and not raw vector arithmetic (`tools/experiment_offsets.py`, `experiment_offsets2.py`):
replaying a raw word-vector arrow (target = current + (b - a)) gives no alignment (0.03; random 0.00), and even the
best playable word only reaches 0.13 -- the 6,132-word vocabulary doesn't sit in most of the 300 directions. Moves along
the 5 directions (each captures its quality at r 0.80-0.90) replay with a match of 0.74 (66% above 0.7) vs 0.00 for a
random neighbour. The cost at the tested setting: picks are less often words the association data links (29% vs 38%);
balancing that is the first tuning task. It also tells the thesis more clearly: meaning as a geometry of *named*
directions.

**Absolute mode (fallback, and the first thing built):** key position sets a target pitch (C4 low ... E6 high);
candidates are the last word's nearest neighbours, re-weighted by pitch fit from the table.

**Think ahead:** after each word plays, a Web Worker scores the candidates for every possible next key (30 keys,
mostly overlapping candidate sets), so a press only looks up an answer that's already there. If the player is faster
than the model, the key falls back to the table-only pick (best fit to the step among the candidates), so nothing
ever stalls. Same fallback while the model is still loading. **No model retraining** is needed for any mode: the
geometry decides where to look, the model judges what makes sense.

## Controls

| control | effect |
|---|---|
| tone | dark <-> bright words (table: brightness) |
| mode | relational <-> absolute key mapping, and/or safe <-> adventurous (step-size scale, sampling temperature) |
| volume | note volume (optionally: quiet <-> loud words) |
| clear / reset | start a new chain |

## Stack

| piece | choice |
|---|---|
| app | Vite + React + TypeScript, static build (no server) |
| model | onnxruntime-web (WASM, single thread), in a Web Worker |
| tokenizer | `tokenizer.json` via the transformers.js tokenizer, or a small WordPiece implementation |
| sound | Web Audio API; words are shown, not spoken (speech synthesis adds unpredictable delay; revisit later) |
| tests | unit tests for the ranking logic; Playwright driving the real app (keys, sliders, displayed words) |

## Hosting

- **App:** Cloudflare Pages on its own domain (free, no bandwidth limits).
- **Model files:** Hugging Face Hub model repo with `model_card.md` as its page (free, versioned, CORS ready).
  The app loads a pinned version; updating the model = upload + change one URL.
- Download: ~27 MB on first visit (model 23 MB, vectors 3.7 MB, table ~0.5 MB), cached afterwards. Long-lived
  cache headers, versioned paths. Optional: int8 vectors (~1.9 MB).
- No COOP/COEP headers needed (single-threaded WASM is fast enough with think-ahead).

## Showing the work

- **"How it works" panel:** a toggle showing, for the last press, the chain, the step (interval -> size and
  direction), the candidates, the model's probabilities and the final pick, plus the **word path drawn in a 2D
  projection** next to the melody's shape (reuse the glove-viz component from the blog). Backed by
  `window.__pt1.lastDecision`, which the Playwright tests read too.
- **Agent testing:** Playwright scripts an agent can run to play sequences, read decisions, and judge them.
- Model card on Hugging Face, public repo with results, a write-up on the blog, credits on the page.
- Optional later: a Docker inference API (FastAPI + onnxruntime) on a free tier, to show model serving.

## Order of work

**Stage 1 -- base app (the bulk of the work)**
1. Bundle from the best model (`tools/export_app_bundle.py`).
2. Worker: load model + tokenizer, score a question; measure real in-browser latency (desktop and phone).
3. Absolute mode: candidates + per-key pitch ranking + think-ahead + fallback.
4. Keyboard UI (reuse the CSS PT-1 drawing), note sounds, sliders.
5. "How it works" panel + debug hook; Playwright tests.

**Status (2026-11-08):** stages 1 and 2 built in `~/Developer/semantic-keyboard` (git). Bands calibrated from data
(`tools/calibrate_bands.py`): close 0.30-0.55, related 0.18-0.30, distant 0.08-0.18, synonym zone > 0.55 excluded.
Agent test: repeated notes ~0.42 similarity, octave leaps ~0.13, rising scales lift every step, synonym-zone picks
0% (absolute mode: 29-71%). Think-ahead ~0.4-0.5 s per note in the browser. Next: stage 3 (below; experiments
done 2026-11-09), hosting, phone check, tuning by ear.

**Stage 2 -- intervals -> steps (small)**
6. Step size and direction from the interval; candidate selection by distance band and rating drift.
7. Agent tests: play scales, leaps and repeated notes; check step sizes and directions in the decisions.

**Stage 3 -- shapes -> shapes, as moves along named directions** (next main feature; experiments done)
8. Tuning experiment (offline): balance move match against the model's judgement and candidate count; target move
   match ~0.7 with the association-linked rate back towards ~38%; check 3-4-note motifs, not just single steps.
9. Ship the directions: a small export (each playable word's position on the 5 directions) in the bundle.
10. Engine: record steps as (interval, move); detect repeated motifs in any key; aim continuing keys at the
    remembered move, fall back to the normal step when nothing matches. Ordinary steps also take their direction
    from the learned directions instead of the single brightness rating.
11. Map view (outside the keyboard; ask the user where): the word path on two named axes (e.g. dark <-> bright,
    calm <-> energetic), fixed for every player, repeated motifs in matching colours, the melody's shape alongside.
12. Plain-language echo line in "how it works"; unit tests for motif and move matching; a Playwright agent test that
    plays a motif and its transposition and reports the move match (the measurable version of the thesis).
13. Tune by ear with the user.

**Ship**
14. Model on HF, app on Cloudflare Pages; credits, model card, blog write-up linking the two.
