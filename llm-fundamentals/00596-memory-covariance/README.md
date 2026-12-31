# F596 · A shared key from adjacent events

**Role and lookup targets passed. The planned pairing gain did not.**
[Plan](../tasks/00584-memory-covariance.md) · [Requirements](../tasks/00584-memory-covariance.json)
· [Loss](../dev/memory_covariance.py) · [Address and readout](../dev/memory_address.py)
· [Fit and replay](../dev/memory_keys.py) · [CPU audit](../dev/memory_covariance_audit.py)
· [Results](/home/user/data/research/llm-fundamentals/exp_00596/001_covariance/results.json)
· [Replay](/home/user/data/research/llm-fundamentals/exp_00596/001_covariance/verify.log)

Paired events recovered every familiar role in three starts. Shuffled events also passed every local lookup. One start reversed both roles.
A second approach that just counted words matched the trained helper
on the original scenes. The effect of pairing is concentrated in the
order of the two slots.

## Signal supplied to the learner

The two sentences in a record change just two words each. The same
two colors appear in the neighboring record, usually accompanied
by different words. F594 already supplied two attention distributions
per sentence and a pretrained word embedding table. Here there are
no role labels, answer labels, reader calls in the loss, sentence
alignment or word classes. Only **which records arrived together**
is supplied in the paired condition.

Reward the first slot when the selected words coincide across records
more often than in the batch background. A word like “box” that is
always present gives no such excess. Both slots get a reward for
varying from one clause to the next. They pay a penalty for choosing
the same word. These last two signals still exist after shuffling.
The score assumes that one role is common and the other varies. It
can exploit both a highly regular grammar and knowledge in Qwen's
embeddings. [S33](../../thalamus-sorter/00033-discount-activity/README.md)
suggested the background control.

## Reading the same four vectors per record

Each cell is **complete scenes out of 128**, requiring eight correct
answers per scene. The replacement set substitutes all 40 names,
objects and colors. No retraining. The three seeds are independent
starts on the same data, not three independent test sets.

| Writer | Original | New verbs | Direct syntax | All new words |
|---|---:|---:|---:|---:|
| Original English | 88 | 84 | 65 | 98 |
| Compact text | 87 | 87 | 87 | 68 |
| Supervised F594 | 87 | 88 | 88 | 65 |
| Paired 596 | 87 | 87 | 86 | 65 |
| Paired 597 | 87 | 87 | 87 | 70 |
| Paired 598 | 87 | 88 | 88 | 66 |
| Shuffled 596 | 87 | 87 | 86 | 59 |
| Shuffled 597 | 54 | 52 | 54 | 47 |
| Shuffled 598 | 88 | 87 | 87 | 65 |
| Co-occurrence counts | 87 | 87 | 87 | 67 |
| Shuffled counts | 59 | 59 | 59 | 67 |

All three paired fits got 945/1,024 answers and 26/62 opposite-order
scenes on the original. Changed verbs gave 945, 944 and 946 rows
and 26, 26 and 27 opposite-order scenes. Unseen words gave 865, 883
and 881 rows and 12, 14 and 12 opposite-order scenes. English got
972 rows and 32 opposite scenes in that last test. Compact text got
882 and 14 respectively. On pilot, unfamiliar words passed the
English and compact reader checks at 236/256 and 224/256.

Paired minus shuffled in complete scenes was **8.33 points**
(5.73 to 11.20) on original wording and **9.38** (6.51 to 12.24)
on changed verbs. Both missed the planned 10 points. The intervals
resample scenes, averaging the three seeds within each. They do
not estimate training-seed uncertainty. The paired advantage
mostly disappears if the one reversed start is excluded.

## What the helper retained

With all content words replaced, the percentage of actual attention
maxima pointing at the intended words was as follows.

| Fit | A color | A object | B color | B person |
|---|---:|---:|---:|---:|
| Paired 596 | 100 | 98.6 | 100 | 99.2 |
| Paired 597 | 100 | 100 | 100 | 100 |
| Paired 598 | 100 | 98.6 | 100 | 100 |
| Shuffled 597 | 0 | 0 | 0.8 | 0 |
| Shuffled 597 scored in reverse | 100 | 100 | 99.2 | 100 |
| Counting rule | 0 | 0 | 100 | 100 |
| Supervised F594 | 99.6 | 98.6 | 100 | 100 |

The counting rule takes the two words missing from the other clause.
It puts the one with higher excess co-occurrence first. For unseen
words it breaks ties by order of appearance. That makes A backwards
and B correct. It can still solve 67 scenes, so end-to-end accuracy
cannot establish the convention on its own.

**Every writer solved 124/124 object pairs and 122/122 owner pairs**
on each familiar-vocabulary address test. This includes pure reorder,
changed verbs, both together and direct phrasing. Two assignments
use the same words. A correct match must switch sides when the
assignment changes. Summing products within the two clauses is
invariant to exchanging the factors, so this test cannot detect a
common role reversal. It also does not test searching a large archive.
Check actual lookup with a bounded index next.

## Reproduction

Use [F590 dependencies](../00590-memory-reader/README.md#reproduction)
and F594 lexical weights and reference rows. Six small fits, 4,096
record pairs, 1,024 steps of 128 pairs per fit, AdamW .0003, clip 1.
All fits took 20.71 s after initialization. Evaluation took 114.76 s
and peaked at 7.05 GB allocated on a 4090. No closed material.

The first scoring pass stopped on a cross-study equality check.
The F594 lexical reference padded every record to seven words per
sentence. Separate tables padded the owner sentences to six.
[Diagnosis](../dev/memory_rounding.py) found 20 of 1,998,848
values differed by up to .00024414, with identical highest words.
Matching width removed every difference. The partial score is
preserved under `isolated-vocabulary`. The corrected readout uses
the same table layout as F594 and compares every original reference
answer. A frozen embedding cache only changes numerical batching.
No fit was repeated and no outcome threshold changed. Subsequent
replay compares every saved test score, selected word and address
comparison. The CPU recount checks every form.

Training revision `837b4b18`, reader revision `8c20a610`,
complete code at `exp/00596`.

```sh
export OUT=$(mktemp -d)
make test pilot fit
make run verify audit rounding
```
