# F471 · How many subwords does a stable address need?

**Both registered tests passed.**
[Plan](../tasks/00459-subword-tags.md) · [Checks](../tasks/00459-subword-tags.json)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00471/001_tags/verified.json)

**Sixteen rare subwords were enough to keep old records accessible
on this panel.** Their 32-byte address put the correct passage in
the top eight for 993 of 1,536 questions, versus 951 with
[F457](../00457-subword-reindex/README.md)'s full lexical index.
Rebuilding the same compact addresses later from decoded
messages led to 992–994 hits across all six writing dates.
The procedure needs one shared 40,000-byte frequency table.

The highest point estimate came from just **eight** rare
subwords. They found 1,030 passages and saved 0.17413 bits per
future subword on average, versus 0.16540 with sixteen and
0.15796 with F457's index. They also gave a wrong address
high initial weight more often. Eight was a secondary comparison
on already studied questions. Test it on new banks before
choosing a permanent budget.

## What caused the improvement?

There are two changes. Replacing each bank's rarity estimates
with one fixed training table **without dropping any subwords**
raised coverage from 951 to 995. Keeping only the rarest 16
then lost two hits on balance. Under the same 16-ID limit, the
first distinct eligible IDs gave 703 hits and a random set
gave 594. The evidence supports the value of a stable table
and selective retention. It does not attribute the gain over
the earlier index to reducing storage alone.

An exact address cannot guarantee an exact message. On the
damaged Latest path, rebuilding a 16-ID address from the oldest
messages still gave 991 top-eight hits against 993 at write time.
The reader selected 988 of those rebuilt hits yet only **two**
produced all 64 correct subwords. The resulting predictions
still saved 0.13017 bits per subword. Keep search, verbatim
recovery and prediction as separate measurements.

## Access and prediction

Bookends across all six date assignments. Offered means that
the true address reached the top eight. Exact also requires the
reader to recover all 64 subwords. Rates use all 1,536 questions
for each assignment. Wrong high counts wrong addresses given
75% initial weight when the relevant passage is in the bank.
Savings are bits per future subword relative to Recent.

| Method | Offered | Selected | Exact | Saved | Wrong high | Missing saved | Missing hurt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bank | 61.91% | 61.91% | 59.74% | 0.15796 | 1.43% | 0.00102 | 83.83% |
| All | 64.78% | 64.78% | 62.49% | 0.16764 | 1.17% | 0.00112 | 83.32% |
| Rare8 | 67.06% | 67.06% | 64.84% | 0.17413 | 2.12% | 0.00050 | 86.22% |
| Rare16 | 64.65% | 64.65% | 62.58% | 0.16540 | 1.56% | 0.00022 | 84.51% |
| Rare32 | 64.58% | 64.58% | 62.33% | 0.16643 | 1.37% | 0.00087 | 83.02% |
| First16 | 45.77% | 45.77% | 43.98% | 0.11524 | 3.39% | 0.00172 | 86.76% |
| Random16 | 38.67% | 38.67% | 37.26% | 0.09524 | 3.32% | −0.00011 | 85.55% |
| ReadAll | 64.79% | 64.79% | 62.49% | 0.16767 | 1.17% | 0.00112 | 83.33% |
| Read8 | 66.92% | 66.92% | 64.82% | 0.17350 | 2.12% | 0.00060 | 86.11% |
| Read16 | 64.64% | 64.64% | 62.62% | 0.16530 | 1.56% | 0.00024 | 84.52% |
| Read32 | 64.59% | 64.59% | 62.33% | 0.16646 | 1.37% | 0.00094 | 83.08% |

## What happens after damage?

Latest with the G0 source. The reader recovers only four of
1,536 originals perfectly when supplied the correct address.
The same scorer and query texts are used throughout.

| Method | Offered | Selected | Exact | Saved | Wrong high | Missing saved | Missing hurt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bank | 61.91% | 61.72% | 0.20% | 0.12542 | 1.37% | 0.00107 | 83.85% |
| All | 64.78% | 64.58% | 0.13% | 0.13260 | 1.24% | 0.00112 | 83.98% |
| Rare8 | 67.06% | 66.99% | 0.26% | 0.13811 | 1.69% | 0.00057 | 86.00% |
| Rare16 | 64.65% | 64.45% | 0.13% | 0.13052 | 1.63% | 0.00020 | 85.22% |
| Rare32 | 64.58% | 64.45% | 0.20% | 0.13182 | 1.30% | 0.00104 | 83.33% |
| First16 | 45.77% | 45.70% | 0.13% | 0.09307 | 3.12% | 0.00173 | 86.39% |
| Random16 | 38.67% | 38.67% | 0.13% | 0.07537 | 2.93% | 0.00023 | 85.87% |
| ReadAll | 64.71% | 64.52% | 0.13% | 0.13209 | 1.24% | 0.00109 | 83.98% |
| Read8 | 66.93% | 66.86% | 0.26% | 0.13787 | 1.69% | 0.00064 | 85.87% |
| Read16 | 64.52% | 64.32% | 0.13% | 0.13017 | 1.69% | 0.00018 | 85.22% |
| Read32 | 64.26% | 64.13% | 0.20% | 0.13096 | 1.30% | 0.00098 | 83.33% |

## Two decisions for Bookends

Rare16 uses Bank as its reference. Read16 uses Rare16. The
coverage margin subtracts 90% of the reference top-eight rate
from the candidate rate and uses percentage points. The gain
margin does the same with savings. Missing is savings against
Recent when the source is absent. Intervals are paired 95%
percentiles. Only coverage uses percentage points.

| Candidate | Coverage margin | Gain | Gain margin | Missing |
| --- | ---: | ---: | ---: | ---: |
| Rare16 G0 | +8.93 [+7.17, +10.72] | +0.16518 [+0.15431, +0.17568] | +0.02329 [+0.01630, +0.03011] | +0.00019 [−0.00107, +0.00162] |
| Rare16 G1 | +8.93 [+7.17, +10.72] | +0.16491 [+0.15391, +0.17550] | +0.02318 [+0.01617, +0.03002] | +0.00024 [−0.00104, +0.00169] |
| Rare16 G2 | +8.93 [+7.17, +10.72] | +0.16528 [+0.15441, +0.17572] | +0.02322 [+0.01624, +0.03005] | +0.00020 [−0.00107, +0.00162] |
| Rare16 G3 | +8.93 [+7.17, +10.72] | +0.16560 [+0.15471, +0.17613] | +0.02318 [+0.01617, +0.03005] | +0.00027 [−0.00101, +0.00172] |
| Rare16 G4 | +8.93 [+7.17, +10.72] | +0.16570 [+0.15474, +0.17625] | +0.02322 [+0.01620, +0.03009] | +0.00024 [−0.00103, +0.00167] |
| Rare16 G5 | +8.93 [+7.17, +10.72] | +0.16571 [+0.15481, +0.17624] | +0.02330 [+0.01631, +0.03014] | +0.00017 [−0.00109, +0.00160] |
| Read16 G0 | +6.46 [+6.17, +6.76] | +0.16492 [+0.15405, +0.17542] | +0.01626 [+0.01482, +0.01753] | +0.00019 [−0.00110, +0.00164] |
| Read16 G1 | +6.53 [+6.21, +6.85] | +0.16531 [+0.15441, +0.17583] | +0.01689 [+0.01522, +0.01864] | +0.00028 [−0.00098, +0.00172] |
| Read16 G2 | +6.46 [+6.17, +6.75] | +0.16518 [+0.15436, +0.17570] | +0.01642 [+0.01501, +0.01775] | +0.00024 [−0.00103, +0.00166] |
| Read16 G3 | +6.40 [+6.13, +6.66] | +0.16524 [+0.15434, +0.17583] | +0.01620 [+0.01485, +0.01739] | +0.00024 [−0.00104, +0.00168] |
| Read16 G4 | +6.40 [+6.13, +6.66] | +0.16534 [+0.15439, +0.17592] | +0.01621 [+0.01486, +0.01740] | +0.00027 [−0.00099, +0.00171] |
| Read16 G5 | +6.46 [+6.17, +6.76] | +0.16581 [+0.15480, +0.17636] | +0.01667 [+0.01502, +0.01835] | +0.00021 [−0.00106, +0.00166] |

Rare16 versus First16 on coverage was +18.88 [+16.08, +21.68]
percentage points and versus Random16 was +25.98 [+23.31, +28.65]
points. The lists built on the originals are identical across
writing dates, so the coverage differences repeat.

For **Compact** require Rare16 to keep at least 90% of Bank's
coverage and exceed both First16 and Random16. For every date
require positive benefits, at least 90% of Bank's savings and
at most 0.005 extra bits per subword with the passage missing.
For **Migration** use the same absolute and 90% limits for Read16
against Rare16 at every date. Require Rare16's present gain
above 0.10 on each point estimate. Require all other criteria
at adverse interval endpoints too.

The compact addresses kept 104.65–104.77% of Bank's present
benefit. Rebuilding kept 99.78–100.24% of Rare16's. When the
source was missing, 84.51% of Rare16 mixtures hurt slightly.
Net effects were close to zero with confidence intervals spanning
zero at all six dates. The largest excess approached the two-bit
sequence limit. A low mean excess is compatible with frequent
small losses.

The individual 95% intervals resample 1,536 questions within
the two banks 5,000 times, seed 4712. A resampled question
carries all methods and rotations together. They are conditional
on these fixed questions, model versions and lexical cues.

## Study design

Use [F442](../00442-subword-lifespan/README.md)'s six generations
as frozen in F457. Bookends practiced the original and preceding
formats on current text. Latest practiced only the preceding
format. The same final G5 decoder reads every age on its path.
The two banks each hold 768 eligible passages and 256 distractors.
Each archive record has 64 subwords. A query observes 32 later
subwords. Predict the following 32. No query shares a four-ID
sequence with its correct preceding passage. Shorter overlaps
remain possible.

Keep each slot and query fixed while rotating the writing dates
through the bank. Each target occurs once at each of the six
dates. Score every question again against the other bank with
the source absent. The ranker never sees a target address,
date, availability or future subword. The open panel has been
studied before. There was no further training or closed exam use.

Count the blocks containing each ID once in the first 65,536
disjoint 64-subword blocks of the F257 TinyStories training
stream. The static weight is `ln(65537 / (1 + block count))`.
Eligible IDs contain at least one ASCII letter. Rarity ties
prefer lower ID. Sum the weights of shared distinct IDs and
keep the eight top passages, resolving ties by lower address.

| Index | IDs per record |
|---|---|
| Bank | All distinct eligible IDs with original bank-specific rarity |
| All | All distinct eligible IDs with static weights |
| Rare8, Rare16, Rare32 | Rarest 8, 16 or 32 original IDs |
| First16 | First 16 distinct eligible IDs in text order |
| Random16 | Uniformly shuffled eligible set, seed 4711, keep 16 |
| ReadAll, Read8, Read16, Read32 | Same static rule after decoding the old root using G5 |

Use the frozen F258 model to predict the observed 32 subwords
from each candidate. Pick the lowest cost, preferring earlier
rank for exact ties. If the lead over the next candidate exceeds
F430's original lexical cutoff of about 24.386 bits, start with
75% weight on this passage. Otherwise use 6.25%. The remaining
weight goes to the Recent view with only the observed text.
Predict each next word before updating both weights using the
probability of the revealed word as in [F437](../00437-subword-backtest/README.md).
The cutoff was never recalibrated for a shorter list of IDs.

## Cost

Count all fixed uint16 slots including padding, plus the
40,000-byte uint32 table shared between both banks. Bank uses
F457's sparse lists and offsets. These bytes cover only the
index. Temporary dense lookup arrays used to score queries
are working memory.

| Index | Address bytes | Shared counts | Total bytes | Bytes per passage |
|---|---:|---:|---:|---:|
| Bank | 240,790 | 0 | 240,790 | 117.57 |
| All | 262,144 | 40,000 | 302,144 | 147.53 |
| Rare8 | 32,768 | 40,000 | 72,768 | 35.53 |
| Rare16 | 65,536 | 40,000 | 105,536 | 51.53 |
| Rare32 | 131,072 | 40,000 | 171,072 | 83.53 |

Migrated indexes cost the same to keep. Creating one requires
decoding all 2,048 messages in that assignment. This study
reused F457's verified decoding for each version. Immutable
indexes need original IDs at writing time. The reader still
requires each 1,024-byte root, far larger than literal storage
at 128 bytes per passage. The retained IDs disclose some
original vocabulary. Ranking scans the whole bank. No runtime
or total compression improvement follows.

Each question still needs eight candidate reads, 760 language
model positions for selection and another 190 for prediction.
The main evaluation shared identical question and full-passage
pairs across treatments. It priced 209,252 observed histories
of 3,244,032 requested and 27,961 future histories of 405,504.
Recent was common to all 1,536 questions. Preflight and audit
checks are additional. Peak GPU reservation was 201,326,592
bytes. Other runs shared the 4090.

## Reproduction

Use source `6a5adadf`, the fundamentals environment, GPU 1 in
PCI order and verified F257, F258, F430, F442 and F457 archives.
See [driver](../dev/subword_tags.py),
[ranking](../dev/tag_index.py), [scoring](../dev/tag_scores.py),
[tests](../dev/test_subword_tags.py), [audit](../dev/audit471.py)
and the [local archive](/home/user/data/research/llm-fundamentals/exp_00471/001_tags).

From this experiment directory use a clean destination.

```sh
export OUT="$(mktemp -d)"
make test preflight
# Check all setup evidence and lab admission
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Six CPU tests and all seven setup groups passed. All found 489
and 506 of 768 targets per bank, above the 40% floor. Shifted
addresses yielded 11 and 4, below 5%. The reference reproduced
all F457 lexical decisions and gains on both paths, checking
62,801 observed and 8,493 future prices against the original
cache. The final replay reproduced every array. The CPU
audit independently rebuilt the counts, selections, rankings,
migrated indexes, price lookups, causal mixture totals,
intervals and decisions. The development suite passed before
and after the study.
