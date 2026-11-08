"""Writes eval/keyboard_eval.jsonl: hand-written keyboard questions with human-judged answers (positions shuffled).

Edit the lists here (or the JSONL directly) to disagree with an answer or add questions.
Usage: python tools/make_keyboard_eval.py eval/keyboard_eval.jsonl
"""
import json, random, sys

rng = random.Random(7)
out = []


def choice(cat, state, question, right, wrong, note=""):
    opts = [right] + wrong
    rng.shuffle(opts)
    out.append({"category": cat, "type": "choice", "state": state, "question": question,
                "options": opts, "answer": opts.index(right), "note": note})


def noul(cat, state, question, yes, note=""):
    out.append({"category": cat, "type": "noul", "state": state, "question": question,
                "options": ["no", "yes"], "answer": int(yes), "note": note})


def score(cat, state, question, levels, level, note=""):
    out.append({"category": cat, "type": "score", "state": state, "question": question,
                "options": levels, "answer": level, "note": note})


def unanswerable(state, question, options, qtype="choice", note=""):
    out.append({"category": "no_good_answer", "type": qtype, "state": state, "question": question,
                "options": options, "answer": None, "note": note or "no option is right: probability should spread"})


# ---- next word: what should the next key play? (easy: one sensible continuation, unrelated distractors)
NEXT_Q = ["Which word should the next key play?", "Which word should come next on the keyboard?",
          "What should the next key say?", "Which word continues the melody best?"]
easy = [("ocean", "wave", "surf", ["tax", "invoice", "carpet"]), ("rain", "umbrella", "wet", ["piano", "ladder", "accountant"]),
        ("night", "moon", "stars", ["spreadsheet", "elbow", "plumber"]), ("bread", "butter", "toast", ["galaxy", "tuba", "lawsuit"]),
        ("winter", "snow", "cold", ["jungle", "desert", "sunburn"]), ("doctor", "hospital", "nurse", ["volcano", "banana", "poetry"]),
        ("music", "melody", "harmony", ["cement", "invoice", "carrot"]), ("fire", "smoke", "ash", ["iceberg", "lettuce", "violin"]),
        ("dog", "leash", "walk", ["cloud", "syrup", "algebra"]), ("kitchen", "oven", "bake", ["comet", "glacier", "verdict"]),
        ("garden", "flower", "petal", ["engine", "tax", "ladder"]), ("school", "teacher", "lesson", ["harpoon", "lava", "tuxedo"]),
        ("sun", "summer", "beach", ["blizzard", "mitten", "sleet"]), ("heart", "love", "romance", ["gravel", "spreadsheet", "wrench"]),
        ("book", "page", "chapter", ["tractor", "onion", "glacier"]), ("forest", "tree", "leaf", ["submarine", "invoice", "keyboard"]),
        ("city", "traffic", "car", ["meadow", "seashell", "lullaby"]), ("storm", "thunder", "lightning", ["cupcake", "slipper", "napkin"]),
        ("coffee", "morning", "breakfast", ["iceberg", "saddle", "pliers"]), ("sleep", "dream", "nightmare", ["hammer", "receipt", "asphalt"])]
for k, (a, b, right, wrong) in enumerate(easy):
    choice("next_word", f"Chain: {a} -> {b}", NEXT_Q[k % 4], right, wrong)
# harder: distractors fit the earlier word or another sense, only one continues from the last word
hard = [("apple", "pie", "crust", ["tree", "orchard", "seed"], "distractors follow 'apple', not 'pie'"),
        ("bank", "money", "cash", ["river", "shore", "fishing"], "distractors are the river sense of 'bank'"),
        ("bat", "baseball", "pitcher", ["cave", "vampire", "wing"], "distractors are the animal sense of 'bat'"),
        ("key", "lock", "door", ["piano", "note", "melody"], "distractors are the piano sense of 'key'"),
        ("spring", "flower", "blossom", ["coil", "mattress", "bounce"], "distractors are the coil sense of 'spring'")]
for k, (a, b, right, wrong, note) in enumerate(hard):
    choice("next_word_hard", f"Chain: {a} -> {b}", NEXT_Q[k % 4], right, wrong, note)

# ---- coherence: is the chain still on track?
COH_Q = ["Is this word chain still coherent?", "Does this sequence still hang together?",
         "Is the chain still on one theme?", "Does this chain make sense?"]
good = ["ocean -> wave -> surf -> board", "winter -> snow -> ice -> skate", "kitchen -> oven -> bread -> butter",
        "night -> moon -> stars -> sky", "garden -> flower -> bee -> honey", "music -> song -> singer -> stage",
        "rain -> cloud -> storm -> thunder", "school -> teacher -> lesson -> homework",
        "beach -> sand -> shell -> tide", "farm -> cow -> milk -> cheese", "space -> rocket -> astronaut -> moon",
        "wedding -> bride -> ring -> cake", "hospital -> doctor -> nurse -> patient", "circus -> clown -> juggler -> tent",
        "library -> book -> shelf -> reader", "orchestra -> violin -> cello -> conductor",
        "mountain -> peak -> snow -> climber", "bakery -> flour -> dough -> oven", "river -> boat -> paddle -> current",
        "camping -> tent -> fire -> marshmallow", "office -> desk -> computer -> meeting",
        "airport -> plane -> pilot -> runway", "zoo -> lion -> tiger -> cage", "theatre -> actor -> stage -> audience"]
bad = ["ocean -> wave -> invoice -> carpet", "winter -> snow -> tax -> elbow", "night -> moon -> spreadsheet -> plumber",
       "kitchen -> oven -> glacier -> verdict", "garden -> flower -> algebra -> wrench", "music -> song -> asphalt -> receipt",
       "rain -> cloud -> tuxedo -> lawsuit", "forest -> tree -> invoice -> pliers",
       "beach -> sand -> mortgage -> violin", "farm -> cow -> laptop -> sonnet", "space -> rocket -> lettuce -> invoice",
       "wedding -> bride -> asphalt -> calculus", "hospital -> doctor -> surfboard -> parsley",
       "circus -> clown -> spreadsheet -> granite", "library -> book -> tractor -> ketchup",
       "orchestra -> violin -> cabbage -> plumbing", "mountain -> peak -> stapler -> lawsuit",
       "bakery -> flour -> helicopter -> tax", "river -> boat -> keyboard -> eyebrow", "camping -> tent -> invoice -> algebra",
       "office -> desk -> volcano -> jellyfish", "airport -> plane -> broccoli -> sermon",
       "zoo -> lion -> mortgage -> thermostat", "theatre -> actor -> asphalt -> cucumber"]
for k, c in enumerate(good):
    noul("coherence", f"Chain: {c}", COH_Q[k % 4], True)
for k, c in enumerate(bad):
    noul("coherence", f"Chain: {c}", COH_Q[k % 4], False, "drifts off after two words")

# ---- timbre: which words suit which notes
for w in ["thunder", "funeral", "cave", "shadow", "grief", "abyss"]:
    noul("timbre", f"Word: {w}", "Would this word sound right on a low, dark note?", True)
for w in ["butterfly", "giggle", "sparkle", "bubble", "sunshine", "daisy"]:
    noul("timbre", f"Word: {w}", "Would this word sound right on a low, dark note?", False)
for w in ["sparkle", "bird", "bell", "twinkle", "sunshine"]:
    noul("timbre", f"Word: {w}", "Would this word suit a high, bright note?", True)
for w in ["thunder", "rumble", "dungeon", "grave", "gloom"]:
    noul("timbre", f"Word: {w}", "Would this word suit a high, bright note?", False)

# ---- new rubrics the model was never trained on (extreme cases only; scored exact and within one)
rubrics = [("How dreamlike is this word?", ["very ordinary", "ordinary", "in between", "dreamlike", "very dreamlike"],
            [("stapler", 0), ("receipt", 0), ("spreadsheet", 0), ("invoice", 0),
             ("unicorn", 4), ("fairy", 4), ("enchanted", 4), ("mermaid", 4)]),
           ("How loud does this word feel?", ["very quiet", "quiet", "medium", "loud", "very loud"],
            [("whisper", 0), ("hush", 0), ("silence", 0), ("murmur", 0),
             ("explosion", 4), ("siren", 4), ("thunder", 4), ("scream", 4)]),
           ("How warm or cold does this word feel?", ["very cold", "cold", "neutral", "warm", "very warm"],
            [("glacier", 0), ("frost", 0), ("icicle", 0), ("blizzard", 0),
             ("fireplace", 4), ("sunburn", 4), ("oven", 4), ("lava", 4)]),
           ("How fast does this word feel?", ["very slow", "slow", "medium", "fast", "very fast"],
            [("snail", 0), ("molasses", 0), ("sloth", 0), ("tortoise", 0),
             ("rocket", 4), ("lightning", 4), ("cheetah", 4), ("bullet", 4)]),
           ("How bright does this word feel?", ["very dark", "dark", "medium", "bright", "very bright"],
            [("cave", 0), ("midnight", 0), ("shadow", 0), ("dungeon", 0),
             ("sunshine", 4), ("sparkle", 4), ("spotlight", 4), ("dazzle", 4)]),
           ("How heavy does this word feel?", ["very light", "light", "medium", "heavy", "very heavy"],
            [("feather", 0), ("bubble", 0), ("balloon", 0), ("cloud", 0),
             ("anvil", 4), ("boulder", 4), ("elephant", 4), ("truck", 4)]),
           ("How soft or hard does this word feel?", ["very soft", "soft", "medium", "hard", "very hard"],
            [("pillow", 0), ("cotton", 0), ("velvet", 0), ("fluffy", 0),
             ("steel", 4), ("diamond", 4), ("granite", 4), ("concrete", 4)]),
           ("How old or new does this word feel?", ["very new", "new", "neither", "old", "very old"],
            [("smartphone", 0), ("startup", 0), ("internet", 0), ("laptop", 0),
             ("fossil", 4), ("castle", 4), ("dinosaur", 4), ("pyramid", 4)])]
for q, levels, items in rubrics:
    for w, lv in items:
        score("new_rubric", f"Word: {w}", q, levels, lv)

# ---- which word suits which key
keys = [("Which word suits the lowest key?", "rumble", ["sparkle", "chirp", "twinkle"]),
        ("Which word suits the highest key?", "chirp", ["rumble", "thud", "boom"]),
        ("Which word suits the lowest key?", "boom", ["whistle", "tinkle", "squeak"]),
        ("Which word suits the highest key?", "squeak", ["growl", "thunder", "drum"]),
        ("Which word would be best for a soft, gentle key?", "lullaby", ["explosion", "siren", "crash"]),
        ("Which word would be best for a loud, punchy key?", "crash", ["whisper", "feather", "hush"]),
        ("Which word fits a happy, major-key melody?", "sunshine", ["funeral", "grief", "despair"]),
        ("Which word fits a sad, minor-key melody?", "sorrow", ["party", "giggle", "confetti"])]
for q, right, wrong in keys:
    choice("key_mapping", "", q, right, wrong)

# ---- no good answer: the honest output is spread-out probability
unanswerable("Word: ocean", "What is the capital of France?", ["water", "salt", "wave", "blue"])
unanswerable("", "Which of these is a prime number?", ["melody", "river", "candle", "stone"])
unanswerable("", "Which of these words was coined in 1987?", ["tree", "rain", "bread", "chair"])
unanswerable("", "Which option is the chemical symbol for gold?", ["song", "cloud", "apple", "train"])
unanswerable("", "Which word is the player's favourite?", ["ocean", "piano", "lamp", "river"], note="unknowable from the input")
unanswerable("Chain: ocean -> wave", "How many keys does the keyboard have?", ["surf", "sand", "shell", "foam"])
unanswerable("Word: butterfly", "Is it raining in Sydney right now?", ["no", "yes"], "noul")
unanswerable("Word: chair", "Was this word typed by a left-handed person?", ["no", "yes"], "noul")
unanswerable("Words: lamp, river", "Will the stock market rise tomorrow?", ["no", "yes"], "noul")
unanswerable("Word: piano", "Is this word's favourite colour blue?", ["no", "yes"], "noul", "nonsense question")

with open(sys.argv[1], "w") as f:
    for q in out:
        f.write(json.dumps(q) + "\n")
print(len(out), "questions")
