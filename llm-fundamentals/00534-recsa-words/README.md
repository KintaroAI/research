# F534 · Finding one earlier use improved real word predictions

**Access, word probability and mean harm all passed.**
[Plan](../tasks/00522-recsa-words.md) · [Checks](../tasks/00522-recsa-words.json)
· [Words and training sources](../dev/recsa_wordbank.py)
· [Stories](../dev/recsa_wordpanel.py) · [Exposure checks](../dev/recsa_wordcheck.py)
· [Training](../dev/recsa_wordtrain.py) · [Search](../dev/recsa_wordsearch.py)
· [Reading](../dev/recsa_wordread.py) · [Scoring](../dev/recsa_wordmetrics.py)
· [Run](../dev/recsa_words.py) · [Tests](../dev/test_recsa_words.py)
· [CPU audit](../dev/audit534.py) · Source `9440e99d` · Tag `exp/00534`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00534/001_words/verified.json)

**On 384 interrupted stories, giving the reader the best earlier
match raised correct first choices from 40 to 65 and saved .810
bits per target [.584, 1.053].** The targets were real nouns,
verbs and adjectives held out as training centers for the
locator. Adaptation to ordinary words helped. Choosing the
hardest additional competitor during training had little clear
advantage over sampling one at random.

The reader received a question at exactly the right time.
An interruption was synthetic. The story, target word and
surrounding phrases were real. This measures predictions at
known repeat opportunities and selected negative controls.
Ordinary text may contain few such opportunities.

## What reached the reader?

On the transfer panel each locator scans 386,228 positions, a median of 1,007
per story. Eligible positions hold one of 192 words at least
512 subwords before the question. Scores use the masked context
at each position and just before the question. The method gets
no target spelling, word class or location. Following the lexical control in
[F385](../00385-subword-fusion/README.md), TF-IDF uses the
same 48 and 32 visible positions and estimates document
frequencies from the training keys. This diagnostic pays for
a full scan.

A hit finds the aligned group of eight containing the source.
Exact finds the source token itself. Other finds the same word
at a different position outside the true group. Top eight counts
a group hit anywhere among the eight best positions.

| Locator | Exact | Hits /384 | Nouns / verbs / adjectives | Top eight | Other |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 40 | 51 | 11 / 21 / 19 | 167 | 1 |
| Name | 55 | 75 | 21 / 29 / 25 | 211 | 2 |
| Random | 109 | 122 | 37 / 40 / 45 | 280 | 4 |
| Hard | 115 | 127 | 40 / 41 / 46 | 285 | 4 |

Hard gained 76 hits [55, 97] over TF-IDF and 52 [35, 69] over
the unchanged name locator, clearing the twelve-hit and positive
lower-bound floors. Relative to the matched Random continuation,
the gain was just five hits [−6, 16]. Both continuations found
more than twice as many groups within their best eight as
they found with the first choice.

## Did it improve the actual prediction?

Freeze [Age4](../00516-recsa-transferage/README.md) throughout.
It preserves nearby details and sees older pooled entries. At
the question only, the reader may replace one older entry in
each layer by the selected group's exact eight tokens, with
their keys positioned 128–121 steps back and combined prior
weight eight. An already exact group leaves Age4 unchanged.
True supplies the correct group. Wrong flips the bit worth 64
in the source position and opens that displaced group using
the same virtual ages. The two supplied addresses are controls.

| Read | Mean bits | Bits saved vs Age4 | First /384 | First by word class |
|---|---:|---:|---:|---:|
| Age4 | 8.544 | — | 40 | 13 / 18 / 9 |
| Wrong | 8.554 | −.010 [−.028, .007] | 42 | 13 / 17 / 12 |
| True | 6.117 | 2.428 [2.089, 2.773] | 89 | 46 / 18 / 25 |
| TF-IDF | 8.209 | .335 [.235, .438] | 48 | 20 / 17 / 11 |
| Name | 8.073 | .471 [.344, .614] | 49 | 22 / 15 / 12 |
| Random | 7.750 | .795 [.582, 1.027] | 62 | 28 / 18 / 16 |
| Hard | 7.734 | .810 [.584, 1.053] | 65 | 32 / 18 / 15 |

First counts the correct ID at rank one among all 10,000
outputs. Hard saved 1.270 bits on nouns, .170 on verbs and
.991 on adjectives. It cleared .10 overall and a nonnegative
mean in each class. The correct groups contributed .790 of
its .810 saved bits. The gain was a third of the benefit of
the supplied source. Even that source saved only .446 bits
on verbs and left the number of verb first choices unchanged.
For Hard against Random the overall gain was .015 [−.132, .151].

The secondary 192 familiar-target stories gave similar retrieval
rates. Name found 36 groups, TF-IDF 28, Random 67 and Hard 63.
Random saved .994 [.728, 1.292] bits, ahead of Hard at .912
[.659, 1.190]. The difference for Hard was −.082 [−.230, .052].
Age4, Random, Hard and True had 25, 41, 38 and 59 first choices.

## What if the source is missing?

| Control | Age4 bits | Hard bits | Extra loss [95% interval] | Correct first |
|---|---:|---:|---:|---:|
| Earlier story removed, 384 | 8.546 | 8.488 | −.058 [−.100, −.023] | 40 → 40 |
| Natural single mention, 96 | 5.879 | 5.869 | −.010 [−.022, .001] | 18 → 19 |

Both upper bounds were below the registered .05-bit limit on
**mean** extra loss. The mean can hide individual errors. In a
descriptive check of the saved probabilities, 99 of 384 removals
and 12 of 96 singletons lost more than .05 bits each. The worst
losses were .950 and .238 bits. On removals Hard fixed two first
choices and lost two. Five removal matches and one singleton
match selected a different occurrence of the actual word.
Even among the 384 positives, 76 lost over .05 bits, with
a worst loss of 4.306 bits. These counts come from subtracting
the target cost at `Age4_idx` from that at `Hard_idx` in each
panel archive, normalizing all 10,000 logits in each row.

A useful next test is to reserve enough of the Age4 probability
on every ID to bound each loss, and measure how much of the
benefit survives that protection.

All bracketed intervals use 5,000 paired percentile resamples
of 16 words within each class, keeping each word's stories
together. The comparisons share a model start and word lists.
Disjoint stories address exact duplication. They do not rule
out similar templates or uncertainty across training seeds.

## What went into the test

Use 768 distinct open TinyStories documents from shards 39–41.
The target word in each story comes from the 64 nouns of
[F353](../00353-subword-placement/README.md) or the 64 verbs and
64 adjectives of [F358](../00358-subword-actions/README.md).
Reserve 32 words of each kind for transfer by frequency rank
within each eight-word group. Require both occurrences to be
one subword with a preceding space. Check that the preceding word
fits the intended use. These screens cannot fully resolve grammar.
All 192 words and detected names disappear behind a single mask
on the locator input. The language model knows the vocabulary.
Transfer means excluding those words as the supervised center
of training keys and questions in these two continuations.

On positives the first occurrence is 65–225 positions before the
second in the original story. Insert 3,072, 7,168, 11,264 or
15,360 unrelated training IDs at a sentence end between them.
Keep the last 32 visible IDs intact. Balance the four lengths
within reporting words and pad on the left to put each question
at 16,382. The question is to predict the actual second
occurrence. The last slot at 16,383 is blank. A second version
of each transfer story removes everything before the interruption
and replaces it with unrelated text, preserving the entire suffix.
Singletons come from other stories with no earlier occurrence
and have only left padding. Unrelated text can contain the word,
even in the controls. A negative means the intended source is
unavailable. It does not imply every possible use is harmful.

Select by source support and seeded sampling before model
scoring. We found 38,063 candidate cases and excluded 96 raw
32-ID questions matching F257 training. The selected questions
are distinct after masking. Neither their masked forms nor the
672 masked source keys matched their corresponding F534 training
or validation views. Check all stored competing keys too.
Each of the 48 transfer words has two pilot stories, eight
positive reporting stories and two singleton stories. Each of
48 familiar words has four reporting stories. We varied the
position of the earlier word. Among 384 transfer stories, 43
nouns, 11 verbs and 51 adjectives appeared in the first 24
subwords, a feature [F528](../00528-recsa-openings/README.md)
found could influence retrieval.

**Before training**, opening the right group on all 96 pilot
stories saved 2.254 bits over Age4 and 2.312 over a wrong group.
The corresponding savings on nouns, verbs and adjectives were
3.066, .516 and 3.180 bits versus Age4 and 3.269, .488 and
3.178 versus Wrong. Both passed .10 overall and positive
savings in every class. Changing the final hidden token did
not change a single pilot logit. Changing a source center to
another candidate left the search views unchanged. The
locator reproduced [F520](../00520-recsa-mining/README.md)'s
70.17% name validation and both test updates passed.

## Two matched continuations

Start from the same F520 Hard checkpoint, here called Name.
The two-layer locator embeds the 24 IDs on each side of a
candidate and the last 32 query IDs. It omits the center and
uses separate output heads. The word table stays frozen.
Select the first two qualifying lowercase occurrences from
each training story, preferring rarer repeated words and
allowing one pair per story. Training does not impose the
grammatical screens. The 65,536 training pairs and 4,096
validation pairs came from separate F257 training regions
between offsets 135M and 275M, beyond the F441 name pairs.
All 96 familiar words occurred in training, with counts
from 13 to 4,471. Sample competing keys from 330M–350M
and use filler starting at 380M, separate from this training,
F520's competing keys and F528's filler. The frozen reader
may know the training text. Templates can also recur.

Run 4,096 AdamW steps per continuation over the same eight
passes. Each query has its 128 batch choices and one extra
same-style competitor. The reverse direction has only the
batch. Style means whether the 24 IDs preceding the center
contain a paragraph break. At each step draw 512 distinct
competing keys of each style. Random chooses uniformly within
the matching style. Hard chooses the highest initial cosine.
The mining pass shared 736,240 key vectors and 65,536 queries.
It evaluated both style pools, 536,870,912 dot products, of
which half were eligible. Same-spelling competitors can be
misleading negatives. Both continuations re-encode their
chosen key during updates.

| Continuation | Mean extra cosine | Same word /524,288 | Step 512 | Step 2,048 | Step 4,096 |
|---|---:|---:|---:|---:|---:|
| Random | .158 | 23,895 | 62.08% | 65.48% | 68.29% |
| Hard | .578 | 33,100 | 62.04% | 67.04% | 68.43% |

Accuracy here means picking one correct key from 128 on the
separate validation stream. Both started at 55.05% and cleared
the 5% early stop. We used the final weights.

## How to reproduce it

Use the [Makefile](Makefile), fresh OUT, GPU 0 and the F146
cache. Supply the open TinyStories sources, F235 source manifest
and F257, F330, F358, F435, F441 and F520 archives. Run
`make test preflight`, inspect and admit, then `make run verify`.
No closed exam was used. The runner checks archive and source hashes, saves each
checkpoint and writes logits, memberships and rankings. Replay
checks all checkpoints on the validation data and repeats mining,
ranking, exact forecasts and pilot checks. The CPU audit verifies
the actual text, exposed inputs, training schedule and competing
choices, ranks, attention requests, forecast scores, uncertainty
and decisions. It does not retrain from scratch or establish
stability across seeds.

Fresh replay produced the same scores and raw arrays. The CPU
audit and both development suites passed. Reusing identical
requests reduced 4,992 reporting forecasts to 3,858 before
batch padding. This is a count of forecasts, with no speed claim.
