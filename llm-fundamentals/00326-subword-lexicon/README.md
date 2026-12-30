# F326 · Can different words share a learned symbol?

**Complete · Passed the literal matching and count comparison criteria**
· [Plan](../tasks/00314-subword-lexicon.md)
· [Study](../dev/subword_lexicon.py) · [Encoder](../dev/lexicon_model.py)
· [Scoring](../dev/lexicon_eval.py) · [Tests](../dev/test_subword_lexicon.py)
· [Audit](../dev/audit326.py) · Code `038d5fe6` · `exp/00326`
· [Results](/home/user/data/research/llm-fundamentals/exp_00326/001_lexicon/verified.json)

**A set of 16 learned symbols matched related excerpts 29.30% of
the time among eight choices.** Chance is 12.50%. Reading needs
only a count of equal integers. One symbol, 304, occurred in 86 of
96 excerpts about musical instruments. Many groups had much weaker
results. The main evidence supports distributed word associations.
A stable dictionary of concepts remains an open question.

## Learning a literal vocabulary

Take [F299](../00299-subword-adjacent/README.md)'s 262,144 training
pairs. Encode a passage of 64 TinyStories subwords and its next 16
with the same model. Average learned 128-dimensional subword vectors
with [F315](../00315-subword-countwords/README.md)'s inverse document
frequency weights. Apply a linear map to 512 scores and retain the
indices of the 16 largest. This discards word order and rank. The
address takes 18 bytes, with nine bits per symbol. No category,
keyword position or document identifier enters the model.

Adjacent learns by identifying the true continuation in a batch of
256, and vice versa. Its forward score counts shared IDs exactly.
A sigmoid supplies the backward gradient, with a penalty on uneven
use. Rotated trains from identical weights with all continuations
displaced by one row. Initial uses those starting weights directly.
Eight passes, 8,192 updates, one seed and the terminal model throughout.
Training on three CPU threads took 171 and 167 seconds respectively
on a shared machine. The encoder has 1,345,536 parameters plus 10,000
fixed weights, 5,422,144 bytes in FP32.

| Validation step | 0 | 256 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---:|---:|---:|---:|---:|---:|
| Adjacent | 4.52% | 17.54% | 24.78% | 28.27% | 25.90% | 26.57% |
| Rotated | 4.52% | 5.17% | 3.50% | 4.07% | 3.77% | 4.43% |

Here the task is 256-way retrieval on 1,024 validation pairs.
Rotated temporarily concentrated on few symbols. At step 1,024
one ID occurred in 61.67% of validation addresses, down to 7.57%
at the end. Even the untrained encoder can exploit repeated words.

## Can it connect different words?

Use [F313](../00313-subword-filtered/README.md)'s 768 excerpts of
16 subwords in 48 galleries. Each query has eight candidates.
The related candidate contains a **different** word in the same
group. Exact excerpts were absent from training. The words can
be familiar, and these galleries have been used for other studies.
Give ties fractional credit. Intervals are 95% paired bootstrap
intervals over galleries, 5,000 draws stratified by orientation.

| Search | Intact | Markers replaced by “thing” | No shared input IDs | Correct and exact |
|---|---:|---:|---:|---:|
| Initial | 12.96% | 10.34% | 12.89% | 11.94% |
| Rotated | 10.88% | 11.23% | 13.65% | 9.65% |
| **Adjacent, 16 symbols** | **29.30%** | **14.37%** | **32.54%** | **25.91%** |
| Same scores, 8 symbols | 26.57% | 13.67% | 26.71% | 23.58% |
| Same scores, 32 symbols | 27.67% | 15.45% | 32.05% | 24.87% |
| Cosine on all 512 scores | 27.34% | 15.10% | 31.77% | 24.61% |

Adjacent scored 29.30% [25.85, 32.90], with 29.54% and 29.06%
in the two directions. The paired margins in percentage points
were +16.34 [12.36, 20.58] over Initial, +18.42 [14.32, 22.44]
over Rotated and +14.93 [11.44, 18.53] over neutral. Its gap
to cosine was +1.95 [−1.43, 5.21]. With a fixed destination
context it scored 27.55%, and with markers moved to different
contexts it scored 21.96%. Both edits can be ungrammatical.

The stricter diagnostic deletes **every** input ID present on both
sides of a gallery before encoding. Each excerpt kept its marker
and 5–15 IDs in total, averaging 9.30. Retrieval still reached
32.54% [28.64, 36.65]. This requires access to the candidate set
and changes content. It rules out exact shared subwords as a
necessary cue here. Learned co-occurrences remain available.

Adjacent used 457 of 512 symbols across the intact panel with
8.52 bits of marginal usage entropy. Its most frequent ID appeared
in 15.49% of excerpts. All 768 complete addresses differed. True
pairs shared 1.28 IDs on average against 0.60 for distractors.
516 of 768 targets shared at least one ID, but so did 2,170 of
5,376 distractors. There were 283 top ties, including nine
queries with no overlap with any candidate.

“Correct and exact” requires choosing the right candidate and
recovering its 16 IDs exactly using the **separate** frozen
[F310 Both](../00310-subword-breadth/README.md) outputs. That reader
alone returned 91.80% given the correct location. Joint performance
was 25.91% [22.78, 29.11], ahead of uniform choice at 11.47% by
14.44 points [11.32, 17.70]. Detail adds 1,024 bytes per excerpt
to the 18-byte address. The original 16 subwords take only 28
packed bytes. This demonstrates retrieval with an existing reader.
The address alone has no decoder.

## Which other methods does this beat?

| Reference on the same questions | Intact | Adjacent minus reference, points |
|---|---:|---:|
| Raw subword set overlap | 14.02% | +15.27 [10.94, 19.58] |
| F310 character trigrams | 14.19% | +15.10 [10.42, 19.68] |
| F310 neural Adjacent | 26.30% | +2.99 [−2.19, 8.35] |
| F310 Both | 28.91% | +0.39 [−3.82, 4.57] |
| F315 co-occurrence counts | 27.86% | +1.43 [−2.61, 5.46] |
| F312 Synopsis literal Count48 | 14.99% | +14.31 [10.58, 18.25] |
| F312 Synopsis vector Fit48 | 37.63% | −8.33 [−12.76, −4.14] |

The planned five-point margin against counts passed. The data
allow either method to lead. [F312](../00312-subword-widerate/README.md)'s
48-byte packet worked especially well when read through its vector
dictionary. Its literal match was rare because it required equal
IDs within the same field. Comparisons span different model sizes,
objectives, metadata and packet sizes.

## What can a single symbol tell us?

For this secondary probe only, use two **labeled** words per group
to pick the ID most enriched in that group. Predict the group of
the other two words by checking the eight selected IDs, splitting
ties. Repeat all six splits. Each excerpt is scored three times
as a held-out word. Group labels enter only this diagnostic after
training. It differs from choosing a destination using all 16 IDs.

| Group | All 16, retrieve | One per group, classify |
|---|---:|---:|
| Vehicles | 13.84% | 13.93% |
| Clothes | 27.17% | 36.94% |
| Instruments | 68.18% | 68.46% |
| Furniture | 17.28% | 33.20% |
| Food | 20.61% | 18.23% |
| Weather | 29.36% | 24.13% |
| Family | 15.30% | 9.16% |
| Utensils and bowls | 42.64% | 32.68% |

One symbol per group achieved 29.59%, falling to 18.47% with
“thing”. Initial and Rotated achieved 11.65% and 12.15% intact.
These folds overlap and reuse just 32 words.

An illustrative case picked after inspection is **304**, selected
for instruments in five of six splits. It appeared with piano
15/24, guitar 24/24, violin 24/24 and drum 23/24, against 17/672
excerpts in other groups. Replacing the marker left it active on
27/96 instrument contexts. Surrounding words can still carry the
topic, including “drumsticks” in one example. For contrast the most
frequent vehicle ID, 248, appeared with car 24/24, truck 6/24,
train 4/24 and boat 0/24. Strong activation on one word can look
like a category. Freeze the symbol choices and test new words,
controlled context swaps and larger pools before inferring meaning.

## Verification and reproduction

The six prior records, pair schedule, all words and both marker
positions passed qualification. The privileged oracle scored 100%
through the packed interface, zero when displaced and 12.50% when
neutral. A toy fit learned all eight associations. Seven tests passed.
A fresh CPU replay matched the score file byte for byte. A separate
NumPy implementation checked input hashes, reconstructed the scores,
unpacked addresses as integers, counted set intersections and
recomputed the intervals, transfer and decision. The closed exam
stayed sealed. Uncertainty covers this panel with the trained weights
fixed. It excludes variation across training seeds or word sets.

From this directory with the [archived inputs](Makefile), PyTorch
2.10.0 and NumPy 2.4.2, create a fresh destination and qualify it.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00314-subword-lexicon.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
