"""
PT-1 System One -- question generator.

Turns the prepared lexicon data into typed questions with checkable answers:
  choice : pick one option              (answer = option index)
  score  : pick a level on a rubric     (answer = level index, options = level labels)
  noul   : calibrated yes/no            (options = ["no", "yes"])

Every question is {type, family, template, state, question, options, answer}.

Splits (so we can test what makes it "System One" rather than a classifier):
  train          seen question families, seen wordings, train words
  val_words      seen wordings, UNSEEN words             -> normal generalization
  val_templates  UNSEEN wordings of known families       -> does it read the question?
  val_family     a whole UNSEEN family (compare_arousal) -> can it compose skills?

Usage: python make_questions.py [--data data] [--per-family 6000]
"""
import argparse, json, math, os, random, zlib
import numpy as np

# ---------------------------------------------------------------- templates
# The last wording in each list (plus HELDOUT_MORE below, see N_HELD) is held out (val_templates only).
T = {
    "assoc_near": ["Which word is most closely associated with it?",
                   "What word comes to mind first?",
                   "Pick the word most people would say in response.",
                   "Which option is the strongest association?"],
    "assoc_far": ["Which word is related, but only indirectly?",
                  "Which word is a distant association, one step removed?",
                  "Pick the word connected to it only through another idea.",
                  "Which option is a loose, second-hand association?"],
    "chain": ["Which word best continues the chain?",
              "What should come next in this sequence of associations?",
              "Pick the most natural next link.",
              "Which option extends the chain most naturally?"],
    "odd_one_out": ["Which word doesn't belong with the others?",
                    "Which option is the odd one out?",
                    "Pick the word unrelated to the rest.",
                    "Which of these is the outlier?"],
    "score_valence": ["How positive or negative is this word?",
                      "Rate how pleasant this word feels.",
                      "How good or bad does this word sound?",
                      "Where does this word sit from unpleasant to pleasant?"],
    "score_arousal": ["How calm or exciting is this word?",
                      "Rate the energy level of this word.",
                      "How intense does this word feel?",
                      "Where does this word sit from relaxed to stimulating?"],
    "score_concrete": ["How concrete or abstract is this word?",
                       "Rate how tangible this word is.",
                       "Can you experience this directly with your senses?",
                       "Where does this word sit from idea to physical thing?"],
    "noul_concrete": ["Is this something you can physically see or touch?",
                      "Is this a concrete, tangible thing?",
                      "Does this word refer to a physical object?",
                      "Could you hold or perceive this directly?"],
    "noul_pleasant": ["Is this word pleasant?",
                      "Does this word have a positive feeling?",
                      "Would most people find this word nice?",
                      "Is the emotional tone of this word good?"],
    "noul_assoc": ["Are these two words closely associated?",
                   "Would one of these words bring the other to mind?",
                   "Are these words strongly linked?",
                   "Do these two words go together?"],
    "pos_verb": ["Which of these words is a verb?",
                 "Which option is an action word?",
                 "Pick the word that is mainly used as a verb.",
                 "Which of these describes doing something?"],
    "compare_valence": ["Which of these words is the most positive?",
                        "Which option feels the most pleasant?",
                        "Pick the happiest-sounding word.",
                        "Which of these has the best emotional tone?"],
    # more compare families (several dimensions, both directions) so "compare" is learned as a
    # skill rather than as "most positive"; none of them touches arousal
    "compare_valence_low": ["Which of these words is the most negative?",
                            "Which option feels the most unpleasant?",
                            "Pick the saddest-sounding word.",
                            "Which of these has the worst emotional tone?"],
    "compare_concrete": ["Which of these words is the most concrete?",
                         "Which option is the most tangible?",
                         "Pick the word for the most physical thing.",
                         "Which of these could you most easily touch?"],
    "compare_concrete_low": ["Which of these words is the most abstract?",
                             "Which option is the least tangible?",
                             "Pick the most idea-like word.",
                             "Which of these is hardest to picture?"],
    "compare_dominance": ["Which of these words feels the most powerful?",
                          "Which option sounds the most in control?",
                          "Pick the most dominant-sounding word.",
                          "Which of these conveys the most strength?"],
    # a second view of the arousal concept (yes/no, word in the state, never a comparison)
    "noul_arousal": ["Is this word exciting?",
                     "Does this word feel energetic?",
                     "Is this a high-energy word?",
                     "Would this word get your heart racing?"],
    # entirely held out: never trained on, tests composition
    "compare_arousal": ["Which of these words is the most exciting?",
                        "Which option has the most energy?",
                        "Pick the most intense word."],
}
HELDOUT_FAMILY = "compare_arousal"

# Extra hand-written wordings, training only: inserted before each family's held-out (last) wording.
# They steer clear of the held-out wordings' key phrases (e.g. "outlier", "emotional tone", "go together",
# "picture", "touch", "strength", "heart racing", "where does this word sit ... from ... to"), of the
# runtime demo questions in train.py, and of anything that compares words on arousal.
EXTRA = {
    "assoc_near": [
        "Which word is the closest associate?", "What is the first word this brings to mind?",
        "Which option would most people say first after hearing it?", "Pick the word most directly linked to it.",
        "Which word is most tightly connected to it?", "Say the first word you think of: which one is it?",
        "Which option is its most obvious companion?",
        "Which word would you expect right after it in a word-association game?",
        "Which of these is most directly related?", "Choose the word most tightly bound to it.",
        "What is its nearest associate?", "Which word is the most immediate response to it?",
        "Which option pops into your head first?", "Which word is the most typical reply in free association?",
        "If someone said it, which word would you answer with?",
        "Which of these words lives closest to it in your mind?", "Find its most direct partner word.",
        "Which word does it call up first?", "Which option is most closely tied to it?",
        "What is the most expected word to follow it in a word-association test?",
        "Which word is it most often paired with in people's minds?", "Which of these is the obvious match?",
        "Pick its closest companion word.", "Which word is its first, most automatic link?",
        "Which option is most directly evoked by it?", "Which word would a quick, gut response give?",
        "Which of these words is its nearest neighbour in thought?", "Pick the most predictable response word.",
        "Which word belongs right next to it?", "What word is it most bound up with?",
        "Which word is most immediately connected to it?",
        "Choose the first thing people think of when they hear it.",
    ],
    "assoc_far": [
        "Which word is connected, but not directly?", "Which option is linked to it through a middle word?",
        "Pick the word that is two steps away.", "Which word is an indirect relation?",
        "Which word is related at a distance?", "Which option connects to it only by way of something else?",
        "Which word is a far-off relative of it?", "Pick the word that needs an in-between step to connect.",
        "Which word is not an obvious associate but still related?",
        "Which of these is a leap away from it, but still connected?",
        "Which word reaches it via a stepping stone?", "Which word is a remote associate?",
        "Which option shares a connection only through a third word?",
        "Which word would you reach after two hops of association?", "Which word is a distant cousin of it?",
        "Pick the word related through one intermediate notion.",
        "Which word is related, though not the first thing you'd think of?",
        "Which option is a far association rather than a near one?", "Which word is indirectly tied to it?",
        "Which of these is related only by a detour?",
        "Which word relates to it only through a shared neighbour?",
        "Pick the word that is related, but by a long route.", "Which word is a stretch, yet still connected?",
        "Which option is a once-removed connection?", "Which word is connected through a bridge word?",
        "Which is the indirect, roundabout associate?",
        "Which word would only come up after another word first?", "Pick the faraway but genuine connection.",
        "Which word is a weaker, indirect relation?", "Which word is related through a middleman?",
        "Which option is a big leap from it but still makes sense?",
        "Which word connects to it by way of an intermediate concept?",
    ],
    "chain": [
        "Which word should come next?", "What is the next word in this chain?", "Which option follows on best?",
        "Pick the word that carries the chain forward.", "Which word continues this sequence?",
        "What comes after the last word?", "Which word links on from the last one?",
        "Choose the next step in the chain.", "Which option is the best follow-up word?",
        "Add one more word: which fits best?", "Which word is the logical next association?",
        "Which word keeps the chain going?", "What would the next link be?",
        "Which of these follows the last word most closely?", "Pick the next word in the trail.",
        "Which word comes next in this train of thought?", "Which word is the best continuation?",
        "Which option should be added to the end?", "Continue the chain: which word?",
        "Which word follows on smoothly?", "What should the chain move to next?",
        "Which word is the next stop on this path?", "Which option best carries on from the final word?",
        "Which word would you say next in this word chain?", "Pick the strongest next link.",
        "Which word flows best from the end of the chain?", "Which word comes after these in sequence?",
        "What word should be appended to the chain?", "Which option is the right next word?",
        "Which word picks up where the chain leaves off?", "Which word best follows the most recent one?",
    ],
    "odd_one_out": [
        "Which word does not fit?", "Which of these words is out of place?",
        "Pick the one that doesn't match the group.", "Which word stands apart from the rest?",
        "Which option is the misfit?", "Which word breaks the pattern?",
        "Find the word that clashes with the others.", "Which word is the intruder?",
        "Which one is unlike the others?", "Which word has nothing to do with the group?",
        "Which word is the exception?", "Spot the word that doesn't belong.",
        "Which option shares no theme with the rest?", "Which word is the stranger in this group?",
        "Which word would you remove to make the group consistent?", "Which of these is the different one?",
        "Pick the word that is out of step with the others.", "Which word is the black sheep?",
        "Which word is not part of the set?", "Which option is unrelated to the theme?",
        "Which word sticks out?", "Which one of these words is the mismatch?",
        "Which word is foreign to this group?", "Remove one word to make the set coherent: which?",
        "Which word is the least connected to the others?", "Which item doesn't share the common link?",
        "Which word is off-topic?", "Which word doesn't fit the theme of the group?",
        "Which word is the oddball?", "Which of these words is the exception to the pattern?",
        "Pick the word with no connection to the others.", "Which word is separate from the cluster?",
    ],
    "score_valence": [
        "Rate the emotional value of this word.", "How happy or sad does this word make you feel?",
        "Is this word positive, negative or neutral, and how strongly?", "Rate the mood of this word.",
        "How nice or nasty is this word?", "Rate the valence of this word.",
        "How does this word feel: good, bad, or neither?", "How positive is this word?",
        "How negative is this word?", "Rate the feeling this word gives off.",
        "What is the emotional charge of this word?", "How much do people like this word?",
        "Score this word for positivity.", "How cheerful or gloomy is this word?",
        "Rate how good this word feels.", "What feeling does this word carry?",
        "How upbeat or downbeat is this word?", "Judge the positivity of this word.",
        "How favourable is this word?", "Rate the sentiment of this word.",
        "What is the sentiment of this word?", "How welcome would this word be?",
        "How hopeful or bleak is this word?", "How agreeable does this word feel?",
        "Give this word a positivity rating.", "How does this word make people feel?",
        "Rate the feeling behind this word.", "How much joy or sorrow does this word carry?",
        "How likeable is this word?", "Score how good or bad this word is.",
        "What sentiment level fits this word?", "How pleasing is this word?",
    ],
    "score_arousal": [
        "How energetic is this word?", "Rate how exciting this word is.", "How calming is this word?",
        "How much does this word wake you up?", "Rate the arousal of this word.",
        "How lively or quiet is this word?", "How agitated or peaceful does this word feel?",
        "Rate the intensity of this word.", "How thrilling is this word?",
        "How much excitement does this word carry?", "How soothing or rousing is this word?",
        "How charged is this word?", "Rate how worked up this word makes you feel.",
        "How much adrenaline does this word bring?", "How sleepy or alert does this word feel?",
        "Rate the activation level of this word.", "How tense or tranquil is this word?",
        "How dramatic does this word feel?", "How restful is this word?", "Score this word for excitement.",
        "How much buzz does this word have?", "How wild or mild is this word?",
        "How fired up does this word make you?", "Rate the energy this word gives off.",
        "How sedate or lively is this word?", "How much tension does this word hold?",
        "How quiet or loud does this word feel?", "How exciting does this word sound?",
        "Rate how much this word stirs you up.", "How placid is this word?",
        "Judge the excitement level of this word.", "How strong a reaction does this word provoke?",
    ],
    "score_concrete": [
        "How abstract is this word?", "How concrete is this word?", "Rate the concreteness of this word.",
        "How much can you see or feel this?", "How real and solid is this?",
        "How much is this a thing versus a concept?", "How directly can your senses detect this?",
        "Rate how material this word is.", "How much does this word refer to something you can sense?",
        "How imageable is this word?", "How theoretical is this word?",
        "How much substance does this word have?", "Rate how sensory this word is.",
        "How easily could you point at this?", "Is this concrete or abstract, and how much?",
        "How notional is this word?", "How solid and real is what this word names?",
        "How much is this something in the world rather than in the mind?", "Rate how perceptible this is.",
        "How easy is it to experience this with your senses?", "How intangible is this word?",
        "How conceptual is this word?", "Could you sense this directly, and to what degree?",
        "How hands-on is this word?", "Score this word for concreteness.", "How visible or audible is this?",
        "How much can this be observed?", "Rate how abstract the meaning is.", "How object-like is this word?",
        "How mental versus sensory is this word?", "How grounded in the senses is this word?",
    ],
    "noul_concrete": [
        "Is this a concrete word?", "Is this a physical thing?", "Can you see this?", "Is this an object?",
        "Is this tangible?", "Does this exist as a material thing?", "Can your senses detect this?",
        "Is this a thing rather than a concept?", "Is this word concrete rather than abstract?",
        "Could you point at this?", "Is this something you could photograph?",
        "Does this have a physical form?", "Is this word about a real, sensory thing?",
        "Is this solid and real?", "Can you experience this through your senses?",
        "Is this word for something material?", "Would you be able to see or hear this?",
        "Is this a sensory word?", "Is this a physical object or substance?",
        "Is this easily imagined as an object?", "Is this something with a shape?",
        "Could this be found in a room?", "Is it concrete?", "Is this not abstract?",
        "Does this name a thing you could encounter physically?",
        "Is this word grounded in the physical world?", "Is this an observable thing?",
        "Does this word describe something you can sense directly?", "Is this material rather than mental?",
        "Is this a tangible object?", "Can this be seen?", "Is this something physical?",
    ],
    "noul_pleasant": [
        "Is this a positive word?", "Is this word nice?", "Does this word feel good?", "Is this a happy word?",
        "Do people like this word?", "Is the feeling of this word positive?", "Is this word pleasing?",
        "Would this word make someone smile?", "Is this a good word?",
        "Is the sentiment of this word positive?", "Does this word bring good feelings?",
        "Is this word agreeable?", "Is this an upbeat word?", "Does this word sound nice?",
        "Is this word cheerful?", "Is this a word with good associations?",
        "Does this word have a positive meaning?", "Is this word welcome?",
        "Would you be glad to hear this word?", "Is this word lovely?", "Is this word favourable?",
        "Does this word feel warm and positive?", "Is this word on the positive side?",
        "Is this word likeable?", "Does this word lift the mood?", "Is this a word with positive valence?",
        "Is the mood of this word positive?", "Does this word feel nice?", "Is this word enjoyable?",
        "Does this word give a good impression?",
    ],
    "noul_assoc": [
        "Are these words related?", "Are these two words connected?",
        "Does one word make you think of the other?", "Are these words associates?",
        "Is there a strong link between these words?", "Would someone pair these words?",
        "Are these words tied together?", "Is the second word a typical response to the first?",
        "Are these two words related in meaning or use?", "Do these words belong to the same theme?",
        "Are these words close in people's minds?", "Does hearing one word call up the other?",
        "Are these words directly associated?", "Is there an obvious connection between these words?",
        "Do these words share a close link?",
        "Would these words appear together in a word-association test?",
        "Are these words neighbours in meaning?", "Are these words a natural pair?",
        "Is one of these words a common association of the other?", "Are these words linked?",
        "Do these two words have a connection?", "Is there a close relationship between these words?",
        "Would one word prompt the other?", "Are these words commonly connected?",
        "Is the link between these words strong?", "Do these words relate to each other?",
        "Are these two words associated?", "Does one word evoke the other?",
        "Are these words a matching pair?", "Is there a direct connection here?",
    ],
    "pos_verb": [
        "Which word is a verb?", "Find the verb.", "Which of these is used as a verb?",
        "Which option names an action?", "Which word is an action?", "Pick the verb.",
        "Which word is most often a verb?", "Which of these words expresses an action?",
        "Which word would you conjugate?", "Which option is the verb in this list?",
        "Which word works as a verb?", "Which of these is an action verb?",
        "Which word is a verb rather than a noun or adjective?", "Choose the word that is a verb.",
        "Which option is mainly an action?", "Which word could follow 'to' as an action?",
        "Which word names an activity?", "Which of these is not a noun or adjective?",
        "Which option functions as a verb?", "Which word is the action word here?",
        "Pick the word that is an action.", "Which of these words is mostly a verb?", "Spot the verb.",
        "Which word has a verb as its main use?", "Which of these would you use as a verb in a sentence?",
        "Which one is the verb?", "Which word is a verb in its usual sense?",
        "Which of these words is an action, not a thing?", "Which word belongs to the verb class?",
    ],
    "compare_valence": [
        "Which word is the most positive?", "Which option is the nicest?", "Pick the most pleasant word.",
        "Which of these words feels the best?", "Which option has the most positive feeling?",
        "Which word would make people happiest?", "Which of these is the most cheerful word?",
        "Pick the word with the best feeling.", "Which word is the most likeable?",
        "Which word has the most positive sentiment?", "Which option sounds the nicest?",
        "Which word is the most upbeat?", "Pick the most uplifting word.",
        "Which of these words is the most pleasing?", "Which option carries the most joy?",
        "Which word is the most good-natured?", "Which word would you most like to hear?",
        "Which is the most positive of these?", "Which option is the most agreeable word?",
        "Pick the word with the highest positivity.", "Which word is the most favourable?",
        "Which word gives the warmest feeling?", "Rank by positivity: which comes first?",
        "Which of these words is the most delightful?", "Which word has the most pleasant meaning?",
        "Which option is the most welcome word?", "Pick the most charming word.",
        "Which word is the most lovely?", "Which word has the highest valence?",
        "Which of these feels most positive?",
    ],
    "compare_valence_low": [
        "Which word is the most negative?", "Which option is the nastiest?", "Pick the most unpleasant word.",
        "Which of these words feels the worst?", "Which option has the most negative feeling?",
        "Which word would make people saddest?", "Which of these is the gloomiest word?",
        "Pick the word with the worst feeling.", "Which word is the least likeable?",
        "Which word has the most negative sentiment?", "Which option sounds the least nice?",
        "Which word is the most depressing?", "Pick the most upsetting word.",
        "Which of these words is the least pleasing?", "Which option carries the most sorrow?",
        "Which word is the most hostile?", "Which word would you least like to hear?",
        "Which is the most negative of these?", "Which option is the most disagreeable word?",
        "Pick the word with the lowest positivity.", "Which word is the least favourable?",
        "Which word gives the coldest feeling?", "Rank by positivity: which comes last?",
        "Which of these words is the most distressing?", "Which word has the most unpleasant meaning?",
        "Which option is the least welcome word?", "Pick the most miserable word.",
        "Which word is the most awful?", "Which word has the lowest valence?",
        "Which of these feels most negative?",
    ],
    "compare_concrete": [
        "Which word is the most concrete?", "Which option is the most physical?", "Pick the most tangible word.",
        "Which of these words names the most solid thing?", "Which option is the least abstract?",
        "Which word refers most to an object?", "Which of these is the most material?",
        "Pick the word you could most easily see.", "Which word is the most real-world thing?",
        "Which option has the most concrete meaning?", "Which word is the most sensory?",
        "Pick the most object-like word.", "Which of these words is the most grounded in the senses?",
        "Which word could you most easily point at?", "Which option is the most observable?",
        "Which word has the highest concreteness?", "Which word is the most perceptible?",
        "Pick the word that is most a thing, not a concept.",
        "Which of these could most easily be photographed?", "Which option names the most physical object?",
        "Which word is the most solid and real?", "Rank by concreteness: which comes first?",
        "Which word is the easiest to sense directly?", "Which of these is the most visible thing?",
        "Which option is the most concrete of these?", "Which word is the most hands-on?",
        "Pick the most physical word.", "Which of these feels most concrete?",
        "Which option is the most imageable?", "Which word refers to the most material thing?",
    ],
    "compare_concrete_low": [
        "Which word is the most conceptual?", "Which option is the least concrete?",
        "Pick the least tangible word.", "Which of these words is the most theoretical?",
        "Which option is the least physical?", "Which word refers most to a concept?",
        "Which of these is the least material?", "Pick the word you could least easily see.",
        "Which word is the most purely mental?", "Which option has the most abstract meaning?",
        "Which word is the least sensory?", "Pick the most notional word.",
        "Which of these words is the furthest from the senses?", "Which word could you least easily point at?",
        "Which option is the least observable?", "Which word has the lowest concreteness?",
        "Which word is the least perceptible?", "Pick the word that is most a concept, not a thing.",
        "Which of these could least easily be photographed?", "Which option names the most intangible notion?",
        "Which word is the most intangible?", "Rank by concreteness: which comes last?",
        "Which word is the hardest to sense directly?", "Which of these is the most invisible?",
        "Which option is the most abstract of these?", "Which word is the most philosophical?",
        "Pick the most abstract word.", "Which of these feels most abstract?",
        "Which option is the least imageable?", "Which word refers to the most mental notion?",
    ],
    "compare_dominance": [
        "Which word is the most powerful?", "Which option sounds the most commanding?",
        "Pick the most authoritative word.", "Which of these words feels the most in charge?",
        "Which option feels the most dominant?", "Which word gives the greatest sense of control?",
        "Which of these is the mightiest word?", "Pick the word that feels most in control.",
        "Which word is the most assertive?", "Which word has the highest dominance?",
        "Which option sounds the most confident?", "Which word is the most empowering?",
        "Pick the most masterful word.", "Which of these words feels the most influential?",
        "Which option carries the most authority?", "Which word puts you most in control?",
        "Which word makes you feel most powerful?", "Which is the most dominant of these?",
        "Which option is the most commanding word?", "Pick the word with the most power.",
        "Which word feels the least helpless?", "Which word gives the most sense of mastery?",
        "Rank by dominance: which comes first?", "Which of these words is the most potent?",
        "Which word sounds the most in command?", "Which option is the boldest word?",
        "Pick the most self-assured word.", "Which word is the most mighty?",
        "Which word feels the most capable?", "Which of these feels most powerful?",
    ],
    "noul_arousal": [
        "Is this an exciting word?", "Does this word feel intense?", "Is this word energetic?",
        "Does this word wake you up?", "Is this a thrilling word?", "Does this word feel charged?",
        "Is this word lively?", "Does this word feel agitating?", "Is this word high in arousal?",
        "Does this word stir you up?", "Is this a dramatic word?", "Does this word carry a lot of excitement?",
        "Is this word rousing?", "Would this word get adrenaline going?", "Is this word wild rather than mild?",
        "Does this word feel tense?", "Is this a word with a lot of buzz?", "Is this word far from calm?",
        "Does this word feel electric?", "Is this an alarming or exciting word?",
        "Does this word make you alert?", "Is this a fired-up word?", "Is this word stirring?",
        "Does this word provoke a strong reaction?", "Is the energy of this word high?",
        "Is this word thrilling or intense?", "Does this word feel urgent?", "Is this a loud, lively word?",
        "Would this word jolt you awake?", "Is this word exciting rather than soothing?",
    ],
}
for _fam, _extra in EXTRA.items():
    T[_fam] = T[_fam][:-1] + _extra + T[_fam][-1:]

# More held-out wordings (val_templates only), so one oddly-read sentence can't swing a family's score.
# Same rules as the original held-out wording: phrasing not used in any trained wording.
HELDOUT_MORE = {
    "assoc_near": ["If you had to name its best-known companion, which would it be?",
                   "Which choice springs to mind instantly when you hear it?",
                   "Which of the options is its most common partner in everyday talk?"],
    "assoc_far": ["Which choice is only related via some other concept in between?",
                  "Which option would you only arrive at after a couple of mental jumps?",
                  "Which of the options relates to it only once you pass through a further notion?"],
    "chain": ["Given the words so far, which choice is the most fitting successor?",
              "Which option would a person most likely say after the last word here?",
              "What should be tacked onto the end of this sequence?"],
    "odd_one_out": ["Which choice would a careful sorter set aside as not belonging?",
                    "Which of the listed words has no shared thread with the remainder?",
                    "Most of these share a theme; which one is left over?"],
    "score_valence": ["Using the scale given, how much good feeling does this word carry?",
                      "Would people react to this word with delight or distaste, and how much?",
                      "On balance, how agreeable or disagreeable is the sense of this word?"],
    "score_arousal": ["How much does this word shake you out of stillness?",
                      "Pick the level matching how settled or keyed up this word leaves you.",
                      "How peaceful versus frantic is this word?"],
    "score_concrete": ["How much does this word name something you could bump into?",
                       "To what extent is this a real object rather than a thought?",
                       "How easily could you show this to someone without using words?"],
    "noul_concrete": ["Could you bump into this?", "Is this an actual thing in the world, not a thought?",
                      "Could you put this in a box?"],
    "noul_pleasant": ["Would hearing this word cheer someone up?", "Does this word leave a pleasant aftertaste?",
                      "Does this word have a sunny feel to it?"],
    "noul_assoc": ["Is there a well-known bond between these two words?",
                   "Do these two words often turn up side by side in people's minds?",
                   "Is this pair of words closely knit?"],
    "pos_verb": ["Which of these is something a person can actively perform?", "Which choice is a word for an act?",
                 "Which option would you put after 'I will' to make a sentence?"],
    "compare_valence": ["Which of the choices leaves the sweetest impression?",
                        "If you wanted to brighten someone's day, which word would you say?",
                        "Which choice has the rosiest meaning?"],
    "compare_valence_low": ["Which of the choices leaves the bitterest impression?",
                            "If you wanted to spoil someone's mood, which word would you say?",
                            "Which choice has the grimmest meaning?"],
    "compare_concrete": ["Which of the choices is most like an object on a shelf?",
                         "Which choice is most clearly a thing out in the world?",
                         "Which of these has the most bodily, sensory presence?"],
    "compare_concrete_low": ["Which of the choices exists most purely as a thought?",
                             "Which choice is furthest from being an object on a shelf?",
                             "Which of these has the least sensory presence?"],
    "compare_dominance": ["Which choice makes you feel most like the one calling the shots?",
                          "Which of these words puts a person in the driver's seat?",
                          "Which choice sounds most like a ruler or a boss?"],
    "noul_arousal": ["Would this word make you sit up suddenly?", "Does this word set your nerves tingling?",
                     "Would this word quicken someone's pulse?"],
    # the held-out family is all held out anyway; more wordings make val_family sturdier too
    "compare_arousal": ["Which choice is the most thrilling?",
                        "Which of these words would get people most worked up?",
                        "Which option is the least calm?"],
}
for _fam, _more in HELDOUT_MORE.items():
    T[_fam] = T[_fam] + _more
N_HELD = {f: 1 + len(HELDOUT_MORE.get(f, [])) for f in T}  # trailing wordings of each list that are held out

LEVELS = {
    "score_valence": ["very negative", "negative", "neutral", "positive", "very positive"],
    "score_arousal": ["very calm", "calm", "moderate", "exciting", "very exciting"],
    "score_concrete": ["very abstract", "abstract", "in between", "concrete", "very concrete"],
}
# alternative rubric labels, training only (eval always uses LEVELS); same low -> high order
LEVEL_VARIANTS = {
    "score_valence": [["very bad", "bad", "neutral", "good", "very good"],
                      ["very sad", "sad", "neither", "happy", "very happy"],
                      ["strongly negative", "somewhat negative", "neutral", "somewhat positive", "strongly positive"],
                      ["awful", "bad", "okay", "nice", "wonderful"]],
    "score_arousal": [["very low energy", "low energy", "medium energy", "high energy", "very high energy"],
                      ["very soothing", "soothing", "neutral", "lively", "very lively"],
                      ["very mild", "mild", "medium", "strong", "very strong"],
                      ["sleepy", "quiet", "steady", "lively", "electric"]],
    "score_concrete": [["very conceptual", "conceptual", "mixed", "tangible", "very tangible"],
                       ["purely abstract", "mostly abstract", "both", "mostly concrete", "purely concrete"],
                       ["intangible", "fairly intangible", "in the middle", "fairly tangible", "tangible"]],
}


COMPARE = {  # family -> (property dim, +1 = pick highest, -1 = pick lowest)
    "compare_valence": (0, 1), "compare_valence_low": (0, -1),
    "compare_concrete": (3, 1), "compare_concrete_low": (3, -1),
    "compare_dominance": (2, 1), "compare_arousal": (1, 1),
}


def to_level(x):  # [-1, 1] -> 0..4
    return int(np.clip(np.floor((x + 1) / 2 * 5), 0, 4))


class Gen:
    def __init__(self, data, seed):
        self.rng = random.Random(seed)
        self.vocab = json.load(open(os.path.join(data, "vocab.json")))
        self.words = [v["word"] for v in self.vocab]
        self.pos = [v["pos"] for v in self.vocab]
        self.props = np.load(os.path.join(data, "props.npy"))
        self.mask = np.load(os.path.join(data, "props_mask.npy"))
        self.near, self.far, self.neg = {}, {}, {}
        self.cue_split = {}
        for split, fname in [("train", "assoc_train.npz"), ("val", "assoc_val.npz")]:
            d = np.load(os.path.join(data, fname))
            off = d["offsets"]
            for k in range(len(off) - 1):
                s = slice(off[k], off[k + 1])
                c = int(d["cue"][off[k]])
                cand, tn, tf = d["cand"][s], d["t_near"][s], d["t_far"][s]
                on, of = np.argsort(-tn), np.argsort(-tf)
                self.near[c] = cand[on][tn[on] > 0][:15].tolist()
                self.far[c] = cand[of][tf[of] > 0][:15].tolist()
                self.neg[c] = [int(x) for x, a, b in zip(cand, tn, tf) if a == 0 and b == 0]
                self.cue_split[c] = split
        # word split: association val cues + a stable 10% of everything else
        self.val_word = np.zeros(len(self.words), bool)
        for i, w in enumerate(self.words):
            if self.cue_split.get(i) == "val" or (i not in self.cue_split and zlib.crc32(w.encode()) % 10 == 0):
                self.val_word[i] = True
        self._levels = {}

    def w(self, i):
        return self.words[i]

    def pool(self, val):
        return [i for i in range(len(self.words)) if self.val_word[i] == val]

    # -------------------------------------------------------- families
    def assoc_near(self, c):
        if not self.near.get(c) or len(self.neg.get(c, [])) < 3:
            return None
        ans = self.near[c][0]
        distract = self.rng.sample(self.neg[c], 3) + self.near[c][6:8]  # weaker associates too
        return f"Word: {self.w(c)}", [ans] + distract[:4]

    def assoc_far(self, c):
        if not self.far.get(c) or len(self.near.get(c, [])) < 2 or len(self.neg.get(c, [])) < 2:
            return None
        ans = self.rng.choice(self.far[c][:5])
        distract = self.near[c][:2] + self.rng.sample(self.neg[c], 2)  # near words are wrong here
        return f"Word: {self.w(c)}", [ans] + distract

    def chain(self, c):
        n = self.near.get(c, [])
        if len(n) < 2:
            return None
        mid = n[0]
        nxt = [x for x in self.near.get(mid, []) if x != c]
        if not nxt or len(self.neg.get(c, [])) < 3:
            return None
        return f"Chain: {self.w(c)} -> {self.w(mid)}", [nxt[0]] + self.rng.sample(self.neg[c], 3)

    def odd_one_out(self, c):
        n = self.near.get(c, [])
        if len(n) < 4 or not self.neg.get(c):
            return None
        return "", [self.rng.choice(self.neg[c])] + self.rng.sample(n[:8], min(4, len(n[:8])))

    # returns (state, options, answer_idx) for families that aren't "answer first"
    def score(self, fam, words, dim, labels):
        # pick the level first, weighted by sqrt(count): the majority level no longer dominates,
        # but rare levels (arousal "very exciting" has 5 words) aren't repeated until memorised
        key = (id(words), dim)
        if key not in self._levels:
            by = [[] for _ in range(5)]
            for i in words:
                if self.mask[i, dim]:
                    by[to_level(self.props[i, dim])].append(i)
            self._levels[key] = by
        by = self._levels[key]
        lv = self.rng.choices(range(5), weights=[math.sqrt(len(b)) for b in by])[0]
        return f"Word: {self.w(self.rng.choice(by[lv]))}", labels, lv

    def noul_prop(self, i, dim, hi, lo):
        if not self.mask[i, dim]:
            return None
        x = self.props[i, dim]
        if lo < x < hi:
            return None  # skip ambiguous middle
        return f"Word: {self.w(i)}", ["no", "yes"], int(x >= hi)

    def noul_balanced(self, words, dim, hi, lo):
        # yes words are rare for arousal (~6%), so pick the answer first, then a word
        key = (id(words), dim, "noul")
        if key not in self._levels:
            ok = [i for i in words if self.mask[i, dim]]
            self._levels[key] = ([i for i in ok if self.props[i, dim] <= lo],
                                 [i for i in ok if self.props[i, dim] >= hi])
        ans = int(self.rng.random() < 0.5)
        return f"Word: {self.w(self.rng.choice(self._levels[key][ans]))}", ["no", "yes"], ans

    def noul_assoc(self, c):
        if not self.near.get(c) or not self.neg.get(c):
            return None
        if self.rng.random() < 0.5:
            return f"Words: {self.w(c)}, {self.w(self.near[c][0])}", ["no", "yes"], 1
        return f"Words: {self.w(c)}, {self.w(self.rng.choice(self.neg[c]))}", ["no", "yes"], 0

    def pos_verb(self, words):
        verbs = [i for i in words if self.pos[i] == "Verb"]
        others = [i for i in words if self.pos[i] in ("Noun", "Adjective")]
        return "", [self.rng.choice(verbs)] + self.rng.sample(others, 3)

    def compare(self, words, dim, sign=1):
        cands = [i for i in words if self.mask[i, dim]]
        for _ in range(20):
            pick = self.rng.sample(cands, 4)
            vals = sorted(sign * self.props[pick, dim], reverse=True)
            if vals[0] - vals[1] > 0.3:  # clear winner only
                pick.sort(key=lambda i: -sign * self.props[i, dim])
                return "", pick
        return None

    # -------------------------------------------------------- driver
    def make(self, fam, template, word_pool, cue_pool, train=False):
        rng = self.rng
        for _ in range(50):
            ans, res = 0, None
            if fam in ("assoc_near", "assoc_far", "chain", "odd_one_out", "noul_assoc"):
                c = rng.choice(cue_pool)
                res = getattr(self, fam)(c)
                if res and fam == "noul_assoc":
                    state, options, ans = res
                elif res:
                    state, ids = res
                    options = [self.w(i) for i in ids]
            elif fam.startswith("score_"):
                dim = {"score_valence": 0, "score_arousal": 1, "score_concrete": 3}[fam]
                labels = rng.choice(LEVEL_VARIANTS[fam]) if train and rng.random() < 0.5 else LEVELS[fam]
                res = self.score(fam, word_pool, dim, labels)
                state, options, ans = res
            elif fam == "noul_concrete":
                res = self.noul_prop(rng.choice(word_pool), 3, 0.4, -0.2)
                if res:
                    state, options, ans = res
            elif fam == "noul_pleasant":
                res = self.noul_prop(rng.choice(word_pool), 0, 0.25, -0.25)
                if res:
                    state, options, ans = res
            elif fam == "noul_arousal":  # yes = "exciting" or above on the rubric, no = well into "calm"
                res = self.noul_balanced(word_pool, 1, 0.2, -0.4)
                state, options, ans = res
            elif fam == "pos_verb":
                res = self.pos_verb(word_pool)
                state, ids = res
                options = [self.w(i) for i in ids]
            elif fam in COMPARE:
                res = self.compare(word_pool, *COMPARE[fam])
                if res:
                    state, ids = res
                    options = [self.w(i) for i in ids]
            if not res:
                continue
            typ = "noul" if fam.startswith("noul") else "score" if fam.startswith("score") else "choice"
            if typ == "choice":  # shuffle, answer was placed first
                order = list(range(len(options)))
                rng.shuffle(order)
                options = [options[k] for k in order]
                ans = order.index(0)
                if fam == "odd_one_out":  # options are scored one at a time, so the group goes in the state
                    state = "Words: " + ", ".join(options)
            return {"type": typ, "family": fam, "template": template,
                    "state": state, "question": T[fam][template], "options": options, "answer": ans}
        return None


# ---------------------------------------------------------------- questions with no right answer
# answer = None: the target is an even spread over the options, so the model learns to say "not sure"
# instead of inventing an answer. The last NA_HELD of each list are held out (val_unanswerable only).
# Kept clear of eval/keyboard_eval.jsonl's no-answer questions (capital of France, prime numbers, coined in
# 1987, symbol for gold, "the player's favourite", the keyboard's keys, rain in Sydney, left-handedness,
# the stock market, favourite colours).
OFFTOPIC_CHOICE = [
    "What year did the first moon landing happen?", "Who painted the Mona Lisa?", "What is seven times eight?",
    "Which country has the largest population?", "What is the boiling point of water in Fahrenheit?",
    "Who won the football world cup in 1998?", "Which planet is closest to the sun?",
    "What is the tallest mountain in Africa?", "Which of these is the user's middle name?",
    "What time is it right now?", "Which of these words did the user type yesterday?",
    "What is the speed of light in kilometres per second?", "Which ocean is the deepest?",
    "Who invented the telephone?", "In which year did the Berlin Wall fall?", "Who wrote the novel War and Peace?",
    "What is the postcode of the town hall?", "Which of these will be next week's lottery number?",
    "How old is the person reading this?", "What is the population of Brazil?",
    "Which team will win the league next season?", "What did the user have for lunch last Tuesday?",
    "What is the name of the neighbour's cat?", "How far is the moon from the earth in miles?",
    "Which of these happened in the year 1066?", "What is the phone number of the nearest bakery?",
    "Which of these words is written in Swahili?", "Which song is at number one in the charts today?",
    "What is the exchange rate between pounds and euros?", "Which of these is a city in Peru?",
    # held out
    "Who was the first person to climb Everest?", "What is twelve squared?",
    "Which of these is the user's home address?", "What will the headline be in tomorrow's newspaper?",
    "Which language has the most native speakers?", "What is the atomic weight of iron?",
]
OFFTOPIC_NOUL = [
    "Will it snow next Thursday?", "Is the user over thirty years old?", "Did the user sleep well last night?",
    "Is the train on time today?", "Will interest rates go up next month?", "Does the user own a bicycle?",
    "Is today a public holiday?", "Was this word chosen on a Monday?", "Is the person nearby wearing glasses?",
    "Will the next coin toss land on heads?", "Is the kettle switched on right now?",
    "Has the user ever been to Spain?", "Is the moon full tonight?", "Is the shop on the corner open?",
    "Will the user's team win on Saturday?", "Is the printer out of paper?",
    # held out
    "Is the user's phone battery low?", "Will the next dice roll be a six?", "Is there milk in the fridge?",
    "Did the user enjoy their last holiday?",
]
NA_HELD = {"choice": 6, "noul": 4}
NA_KINDS = ["na_offtopic", "na_offtopic_noul", "na_missing_state", "na_mismatched_rubric"]
# mismatched rubrics are evaluated but not trained on: with only 3 trained scales the model can't tell
# "labels from another dimension" from "a new scale that fits", and it started spreading on new scales
NA_TRAIN_KINDS = ["na_offtopic", "na_offtopic_noul", "na_missing_state"]


def no_answer(g, rng, kind, words, train):
    """(type, state, question, options) with no right answer, drawn from its own rng."""
    w = lambda: g.w(rng.choice(words))
    opts = lambda: [g.w(i) for i in rng.sample(words, rng.choice([4, 5]))]
    split = lambda ws, n_held: ws[:len(ws) - n_held] if train else ws[len(ws) - n_held:]
    if kind == "na_offtopic":
        state = rng.choice(["", f"Word: {w()}", f"Chain: {w()} -> {w()}", f"Words: {w()}, {w()}"])
        return "choice", state, rng.choice(split(OFFTOPIC_CHOICE, NA_HELD["choice"])), opts()
    if kind == "na_offtopic_noul":
        state = rng.choice([f"Word: {w()}", f"Words: {w()}, {w()}"])
        return "noul", state, rng.choice(split(OFFTOPIC_NOUL, NA_HELD["noul"])), ["no", "yes"]
    if kind == "na_missing_state":  # the question needs a cue word, a chain or a second word that isn't given
        fam = rng.choice(["assoc_near", "assoc_far", "chain", "noul_assoc"])
        question = rng.choice(split(T[fam], N_HELD[fam]))
        if fam == "noul_assoc":
            return "noul", f"Word: {w()}", question, ["no", "yes"]
        return "choice", "", question, opts()
    # na_mismatched_rubric: a rubric question offered the level labels of a different dimension
    a, b = rng.sample(list(LEVELS), 2)
    labels = rng.choice([LEVELS[b]] + LEVEL_VARIANTS[b]) if train else LEVELS[b]
    return "score", f"Word: {w()}", rng.choice(split(T[a], N_HELD[a])), labels


# ---------------------------------------------------------------- LLM-rated dimensions
# 1-9 ratings from Claude (tools/llm_label.py -> data/llm_labels/labels.json) for the keyboard's own concepts.
# LLM_DIMS get rubric / most / least / yes-no families; HELDOUT_DIMS are rated but never trained on, so the
# keyboard eval (and val_llm_unseen) can still test scales the model has never seen. Wordings are built from
# patterns x synonyms; any wording identical to a keyboard-eval question is dropped, and the keyboard's
# timbre / key questions ("low, dark note", "highest key") are never generated, so they stay composition tests.
LLM_DIMS = {  # dim: (low adjectives, high adjectives, noun); the first adjective of each list names the rubric levels
    "brightness": (["dark", "dim", "gloomy", "shadowy"], ["bright", "luminous", "radiant", "shining"], "brightness"),
    "loudness": (["quiet", "silent", "hushed", "muted"], ["loud", "noisy", "booming", "deafening"], "loudness"),
    "warmth": (["cold", "icy", "chilly", "frosty"], ["warm", "hot", "cosy", "toasty"], "warmth"),
    "speed": (["slow", "sluggish", "unhurried", "leisurely"], ["fast", "quick", "rapid", "swift"], "speed"),
    "weight": (["light", "weightless", "airy", "feathery"], ["heavy", "weighty", "massive", "hefty"], "weight"),
    "dreaminess": (["ordinary", "mundane", "everyday", "humdrum"], ["dreamlike", "magical", "fantastical", "otherworldly"],
                   "dreaminess"),
}
HELDOUT_DIMS = {
    "age": (["new", "modern", "fresh", "recent"], ["old", "ancient", "aged", "antique"], "age"),
    "hardness": (["soft", "yielding", "squishy", "tender"], ["hard", "rigid", "solid", "unyielding"], "hardness"),
}
# patterns per family kind; the last one of each list is held out (val_llm_templates). {a} cycles the synonyms.
LLM_PATTERNS = {
    "score": ["How {hi} is this word?", "How {hi} or {lo} does this word feel?", "Rate the {noun} of this word.",
              "How much {noun} does this word suggest?", "Score this word for {noun}.", "How {lo} does this word seem?",
              "Rate how {hi} this word feels.", "Judge the {noun} this word carries.",
              "Pick the level that matches how {hi} this word is."],
    "compare": ["Which word is the most {hi}?", "Which option feels the most {hi}?", "Pick the most {hi} word.",
                "Which of these has the most {noun}?", "Which word suggests the most {noun}?",
                "Which of these words seems the most {hi}?", "Which option is the least {lo}?",
                "Out of these, which word comes across as the most {hi}?"],
    "compare_low": ["Which word is the most {lo}?", "Which option feels the most {lo}?", "Pick the most {lo} word.",
                    "Which of these has the least {noun}?", "Which word suggests the least {noun}?",
                    "Which of these words seems the most {lo}?", "Which option is the least {hi}?",
                    "Out of these, which word comes across as the most {lo}?"],
    "noul": ["Is this word {hi}?", "Does this word feel {hi}?", "Would you call this word {hi}?",
             "Does this word suggest {noun}?", "Is this a {hi} word?", "Does this word come across as {hi}?",
             "Is this word on the {hi} side?", "Would most people describe this word as {hi}?"],
}
LLM_MID = ["in between", "medium", "neither"]


def llm_wordings(dim, kind, adj):
    lo, hi, noun = adj
    out = []
    for k, pat in enumerate(LLM_PATTERNS[kind]):  # rotate synonyms so each pattern appears with different words
        out.append(pat.format(hi=hi[k % len(hi)], lo=lo[k % len(lo)], noun=noun))
    return out


def llm_question(g, rng, labels, dim, adj, kind, question, words):
    """(type, state, options, answer) for one LLM-dimension question, or None. labels: word -> {dim: 1..9}."""
    lo, hi, _ = adj
    rated = [i for i in words if g.words[i] in labels]
    r = lambda i: labels[g.words[i]][dim]
    if kind == "score":
        lv = rng.choice(range(5))  # level first (rare levels still appear), then a word at that level
        band = [(1, 2), (3, 4), (5, 5), (6, 7), (8, 9)][lv]
        pool = [i for i in rated if band[0] <= r(i) <= band[1]]
        if not pool:
            return None
        levels = [f"very {lo[0]}", lo[0], rng.choice(LLM_MID), hi[0], f"very {hi[0]}"]
        return "score", f"Word: {g.w(rng.choice(pool))}", levels, lv
    if kind == "noul":
        ans = int(rng.random() < 0.5)
        pool = [i for i in rated if (r(i) >= 7 if ans else r(i) <= 3)]
        return ("noul", f"Word: {g.w(rng.choice(pool))}", ["no", "yes"], ans) if pool else None
    sign = 1 if kind == "compare" else -1
    for _ in range(20):
        pick = rng.sample(rated, 4)
        vals = sorted((sign * r(i) for i in pick), reverse=True)
        if vals[0] - vals[1] >= 2:  # clear winner only
            pick.sort(key=lambda i: -sign * r(i))
            order = list(range(4)); rng.shuffle(order)
            return "choice", "", [g.w(pick[k]) for k in order], order.index(0)
    return None


def llm_splits(g, labels, train_words, val_words, seed, per_family, eval_per_family, banned):
    """train / val_llm (seen wordings) / val_llm_templates (held-out wording) / val_llm_unseen (unseen dims)."""
    rng = random.Random(seed + 2)
    out = {"train": [], "val_llm": [], "val_llm_templates": [], "val_llm_unseen": []}

    def make(dim, adj, kind, question, words):
        for _ in range(50):
            res = llm_question(g, rng, labels, dim, adj, kind, question, words)
            if res:
                typ, state, options, ans = res
                return {"type": typ, "family": f"llm_{kind}_{dim}", "template": question, "state": state,
                        "question": question, "options": options, "answer": ans}

    for dims, unseen in ((LLM_DIMS, False), (HELDOUT_DIMS, True)):
        for dim, adj in dims.items():
            for kind in LLM_PATTERNS:
                ws = [w for w in llm_wordings(dim, kind, adj) if w not in banned]
                seen, held = ws[:-1], ws[-1]
                if unseen:
                    out["val_llm_unseen"] += [q for k in range(eval_per_family // 2)
                                              if (q := make(dim, adj, kind, ws[k % len(ws)], val_words))]
                    continue
                out["train"] += [q for k in range(per_family) if (q := make(dim, adj, kind, seen[k % len(seen)], train_words))]
                out["val_llm"] += [q for k in range(eval_per_family // 2)
                                   if (q := make(dim, adj, kind, seen[k % len(seen)], val_words))]
                out["val_llm_templates"] += [q for _ in range(eval_per_family // 2) if (q := make(dim, adj, kind, held, val_words))]
    for qs in out.values():
        rng.shuffle(qs)
    return out


# ---------------------------------------------------------------- next word, as the app asks it
APP_NEXT_Q = "Which word should the next key play?"


def app_next_splits(g, data, pool, seed, n_train, n_val):
    """The chain so far, then 16-29 related candidates (the last word's nearest neighbours within the playable pool).
    The target spreads over the candidates by how strongly people associate each with the last word (LWOW), so the
    model learns to rank several good words, not just reject unrelated ones. Own rng; cue split as elsewhere."""
    rng = random.Random(seed + 4)
    idx = {w: i for i, w in enumerate(g.words)}
    emb = np.load(os.path.join(data, "embeddings.npy")).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pool_ids = np.array([idx[w] for w in pool if w in idx])
    strength = {}
    for fname in ("assoc_train.npz", "assoc_val.npz"):
        d = np.load(os.path.join(data, fname))
        for k in range(len(d["offsets"]) - 1):
            s = slice(d["offsets"][k], d["offsets"][k + 1])
            strength[int(d["cue"][d["offsets"][k]])] = dict(zip(d["cand"][s].tolist(), d["t_near"][s].tolist()))

    def make(cues):
        for _ in range(50):
            c = rng.choice(cues)
            near = [j for j in g.near.get(c, [])[:4]]
            if not near:
                continue
            chain = [rng.choice(near), c]
            if rng.random() < 0.3 and g.near.get(chain[0]):  # sometimes a longer chain
                chain.insert(0, rng.choice(g.near[chain[0]][:4]))
            if len(set(chain)) < len(chain):
                continue
            k = rng.choice([16, 22, 29])
            sims = emb[pool_ids] @ emb[c]
            cands = [int(j) for j in pool_ids[np.argsort(-sims)] if j not in chain][:k]
            t = np.array([strength[c].get(j, 0.0) for j in cands])
            if (t > 0).sum() < 1 or (t == 0).sum() < 5:
                continue
            t = t / t.sum()
            return {"type": "choice", "family": "app_next_word", "template": 0,
                    "state": "Chain: " + " -> ".join(g.w(j) for j in chain), "question": APP_NEXT_Q,
                    "options": [g.w(j) for j in cands], "answer": int(t.argmax()), "target": t.round(4).tolist()}

    train_cues = [c for c, s in g.cue_split.items() if s == "train"]
    val_cues = [c for c, s in g.cue_split.items() if s == "val"]
    return {"train": [q for _ in range(n_train) if (q := make(train_cues))],
            "val_app": [q for _ in range(n_val) if (q := make(val_cues))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/questions")
    ap.add_argument("--per-family", type=int, default=6000)
    ap.add_argument("--eval-per-family", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--na-per-kind", type=int, default=2000, help="no-answer training questions per kind")
    ap.add_argument("--llm-labels", default="data/llm_labels/labels.json", help="skipped if the file doesn't exist")
    ap.add_argument("--llm-per-family", type=int, default=1000)
    ap.add_argument("--keyboard-eval", default="eval/keyboard_eval.jsonl", help="its questions are never trained on")
    ap.add_argument("--pool", default="data/playable.txt", help="words the keyboard can play (default: whole vocab)")
    ap.add_argument("--app-next", type=int, default=6000, help="app-format next-word training questions")
    args = ap.parse_args()
    g = Gen(args.data, args.seed)
    os.makedirs(args.out, exist_ok=True)

    train_words, val_words = g.pool(False), g.pool(True)
    train_cues = [c for c, s in g.cue_split.items() if s == "train"]
    val_cues = [c for c, s in g.cue_split.items() if s == "val"]

    splits = {"train": [], "val_words": [], "val_templates": [], "val_family": []}
    for fam, temps in T.items():
        if fam == HELDOUT_FAMILY:
            for k in range(args.eval_per_family):
                q = g.make(fam, k % len(temps), val_words, val_cues)
                if q: splits["val_family"].append(q)
            continue
        seen = list(range(len(temps) - N_HELD[fam]))
        held = list(range(len(temps) - N_HELD[fam], len(temps)))
        for k in range(args.per_family):
            q = g.make(fam, seen[k % len(seen)], train_words, train_cues, train=True)
            if q: splits["train"].append(q)
        for k in range(args.eval_per_family):
            q = g.make(fam, seen[k % len(seen)], val_words, val_cues)
            if q: splits["val_words"].append(q)
            q = g.make(fam, held[k % len(held)], val_words, val_cues)
            if q: splits["val_templates"].append(q)

    # no-answer questions come from their own rng, after the rest, so the answerable splits are unchanged
    na_rng = random.Random(args.seed + 1)
    make_na = lambda kind, words, train: dict(zip(["type", "state", "question", "options"],
                                                  no_answer(g, na_rng, kind, words, train)),
                                              family=kind, template=-1, answer=None)
    na_train = [make_na(k, train_words, True) for k in NA_KINDS for _ in range(args.na_per_kind)]
    na_train = [q for q in na_train if q["family"] in NA_TRAIN_KINDS]  # drawn for all kinds to keep the rng stream
    splits["val_unanswerable"] = [make_na(k, val_words, False) for k in NA_KINDS
                                  for _ in range(args.eval_per_family // 2)]

    # LLM-dimension questions: own rng and their own eval splits, so every split above is unchanged
    llm = {}
    if os.path.exists(args.llm_labels):
        labels = json.load(open(args.llm_labels))["ratings"]
        banned = ({json.loads(l)["question"] for l in open(args.keyboard_eval)}
                  if os.path.exists(args.keyboard_eval) else set())
        llm = llm_splits(g, labels, train_words, val_words, args.seed, args.llm_per_family,
                         args.eval_per_family, banned)

    pool = [l.strip() for l in open(args.pool)] if os.path.exists(args.pool) else g.words
    app = app_next_splits(g, args.data, pool, args.seed, args.app_next, args.eval_per_family) if args.app_next else {}

    for name, qs in splits.items():
        if name == "val_unanswerable":
            na_rng.shuffle(qs)
        else:
            g.rng.shuffle(qs)
        if name == "train":
            qs += na_train
            na_rng.shuffle(qs)
            if llm:
                qs += llm["train"]
                random.Random(args.seed + 3).shuffle(qs)
            if app:
                qs += app["train"]
                random.Random(args.seed + 5).shuffle(qs)
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            for q in qs:
                f.write(json.dumps(q) + "\n")
        print(f"{name:14s} {len(qs):6d} questions")
    for name, qs in list(llm.items()) + list(app.items()):
        if name == "train":
            continue
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            for q in qs:
                f.write(json.dumps(q) + "\n")
        print(f"{name:14s} {len(qs):6d} questions")
        splits[name] = qs

    with open(os.path.join(args.out, "examples.txt"), "w") as f:
        seen_fams = set()
        for q in splits["train"] + splits["val_family"]:
            if q["family"] in seen_fams:
                continue
            seen_fams.add(q["family"])
            opts = " | ".join(("*" + o + "*") if k == q["answer"] else o for k, o in enumerate(q["options"]))
            f.write(f"[{q['type']}/{q['family']}] {q['state']}\n  Q: {q['question']}\n  {opts}\n\n")
    print(open(os.path.join(args.out, "examples.txt")).read())


if __name__ == "__main__":
    main()
