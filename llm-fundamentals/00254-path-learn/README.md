# F254 · Can native 16K training recover both text and recall?

**Negative for recovery and 8K retention** · [Plan](../tasks/00242-path-learn.md)
· [Driver](../dev/path_learn.py) · [Tests](../dev/test_path_learn.py)
· [Audit](../dev/audit254.py) · Source `ffd8bdf3` · `exp/00254`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00254/001_learn/verified.json)

**Training on 16K for 1,000 updates more than halved the
ordinary loss in the later 8K, yet recovered very few names.**
Dense reached three and six wins out of 128 on the two starts.
It needed 64 on each. Every reader also paid more bits per byte on the
original 8K text. We stopped the 16K search comparison at the
Dense prerequisite, leaving Key4 at that length unresolved.

## One continuation, no checkpoint choice

[F249](../00249-path-length/README.md) found that the original
Dense model lost almost every paired name at 16K. Even giving an
unchanged 8K pilot the positions of a later region reproduced
the collapse in [F252](../00252-path-position/README.md).
Here the model receives training examples at those positions.

Start from [F231](../00231-fold-tune/README.md)'s continued Dense
and [F238](../00238-recent-tune/README.md)'s continued Recent
checkpoints at 5,000 updates. Keep their original sinusoidal
positions and train every parameter for exactly 1,000 more
updates. Each update sees a contiguous 16,384-byte prompt
instead of the earlier two 8,192-byte prompts. Every next-byte
target counts equally. Key4 uses the terminal Recent weights
at evaluation and gets no training of its own.

All four fits use the same 16,384,000 TinyStories training
targets in the same order. Exclude the 8K continuation windows
from both starts. Draw without replacement using a NumPy
seed-254 permutation of the 100,000 possible 16K target rows.
The underlying training stream was used in F157. No name
supervision, report examples or additional replay enter the
continuation. No other checkpoints were scored.

Keep the F231 optimizer settings. Fresh AdamW starts with
zero moments, betas 0.9 and 0.95, weight decay 0.05 and
gradient norm clipping at one. Ramp the learning rate linearly
over 100 steps to 0.00003 and hold. Use BF16 mixed precision
with FP32 weights, loss and tree reductions on one RTX 4090.
Inference uses [F244](../00244-path-precision/README.md)'s
all-position BF16 kernels. Recent keeps the current causal
128-byte block and 1, 1, 1 and 4 exact previous blocks by
layer, with older context represented by weighted means.
In layer four Key4 also descends from the four highest-ranked
pooled keys per eligible head and query, retaining each sibling.

## What happened during training?

The three BPB columns average the reported next-byte training
loss in the indicated 100-step intervals across entire prompts.
The gradient column gives the mean norm before clipping in the
last interval. Times cover updates, checks and final save after
CUDA graph capture. They exclude evaluation.

| Fit | BPB 1–100 | BPB 401–500 | BPB 901–1,000 | Clipped /1,000 | Gradient norm | Seconds |
|---|---|---|---|---|---|---|
| 1461 Dense | 2.2609 | 1.8126 | 1.6301 | 1,000 | 41.95 | 22.8 |
| 1461 Recent | 2.2005 | 1.5338 | 1.1461 | 1,000 | 25.85 | 26.9 |
| 1462 Recent | 2.2565 | 1.5095 | 1.1816 | 1,000 | 18.24 | 26.9 |
| 1462 Dense | 2.2833 | 1.7820 | 1.5225 | 1,000 | 45.20 | 22.9 |

Every update exceeded the clipping threshold. All four training
curves were still declining. Recent finished with a lower
training cost on each start. This does not establish a gain
on held-out 16K passages. The training cost includes both
halves and the readers began with different weights.

## Dense recovery at 16K

Use the same 128 F249 paired questions, retaining 800–1,279
intervening bytes between the first name and the answer.
In the two versions of each story, sum causal log probabilities
of the two whole candidate spellings. Both strict preferences
must follow the earlier spelling. Influence is the median half
swing in log odds in bits. For ordinary text, score the same
262,144 next-byte targets as F249 from the last 8K of each of
32 report windows. BPB means bits per byte.

Require Dense at each start to win at least 64 pairs with
positive influence and to cost at most 0.05 extra BPB relative
to its own earlier 8K average. A miss stops the 16K search
comparison on both starts. The baseline counts are from F249.

| Start | Wins /128 | Gained / lost | Influence | BPB | BPB change [95%] |
|---|---|---|---|---|---|
| 1461 | 0 → 3 | 3 / 0 | 0.0202 → 0.0755 | 5.23633 → 2.41057 | −2.82576 [−2.89277, −2.75934] |
| 1462 | 1 → 6 | 6 / 1 | 0.0201 → 0.1677 | 5.36162 → 2.22524 | −3.13638 [−3.32554, −2.95051] |

All 32 windows improved on both starts. The new averages
still exceeded their limits of 0.82077 and 0.81379 BPB.
Median influence stayed positive but far below the 6.67
and 7.35 bits that the starting readers achieved at 8K.
The matching names cost 15.40 and 14.96 bits on average
after training. Both paired win changes had lower 95% bounds
of zero. In the diagnostic subset of 114 names initially
pooled at every tested length, Dense won three and five.

**Dense missed the recall and loss requirements on both
starts.** Per plan we skipped both Recent and Key4 at 16K.
The registered checks for Key4's relative recall, gain over
Recent and loss versus Dense remain unevaluated there.

## Does the original 8K text performance survive?

Measure each terminal reader on the original F249 8K text.
Require at most 0.01 extra BPB for each reader on each start.
Each interval uses paired draws of 32 windows. All paired
intervals in this report use 5,000 bootstrap draws with
NumPy seed 249, holding model weights fixed. Intervals on
longer prompts are descriptive because the histories overlap.

| Start | Reader | Original BPB | Continued BPB | BPB change [95%] | Result |
|---|---|---|---|---|---|
| 1461 | Dense | 0.770774 | 0.813467 | +0.042692 [+0.040168, +0.045563] | miss |
| 1461 | Recent | 0.766122 | 0.827710 | +0.061588 [+0.058537, +0.064761] | miss |
| 1461 | Key4 | 0.766401 | 0.828273 | +0.061873 [+0.058796, +0.065046] | miss |
| 1462 | Dense | 0.763790 | 0.818183 | +0.054393 [+0.051541, +0.057369] | miss |
| 1462 | Recent | 0.759668 | 0.824201 | +0.064532 [+0.061483, +0.067599] | miss |
| 1462 | Key4 | 0.760072 | 0.825026 | +0.064955 [+0.062004, +0.067883] | miss |

Each of the 32 windows regressed for each reader on each
start. Even the smallest single-window increase was 0.02834
BPB. Key4 and Recent share weights and show similar declines.
This is a loss of ordinary text quality under continued
training, with no direct measurement of short-context
spelling retention.

## Checks and limits

The preflight reproduced all 256 archived window losses
exactly. All 1,000 training rows, 408 story and pilot layouts
and 96 ordinary text alignments passed. Twelve updates on a
disposable copy of each starting point confirmed fresh moments,
the intended rates and actual movement. Earlier logits were
unchanged under suffix edits. The minimum response to visible
edits was 9.5625. Differentiable Recent attention agreed with
direct FP64 at both window widths within 0.414% relative L2
for values and 0.371% for query, key and value gradients.
Independent pilot reductions agreed within 9.24 × 10⁻¹⁴ bits.

Replaying the four terminal checkpoints with alternate FP64
reductions reproduced the 1,024 measured full-name scores within
1e−6 bits and 256 text-window scores within 1e−8 BPB. Independent
CPU checks agreed on the training order, manifests, all 4,000
logged updates, paired outcomes, intervals and decision.
Six CPU tests and the final topic suite passed.

This tests adaptation at a familiar 800–1,279-byte gap inside
a longer prompt. It leaves retrieval across a 16K gap, 32K
transfer, 8K name retention and generation quality unresolved.
An equal-step 8K continuation from the same checkpoints would
be needed to isolate the effect of the new positions from
extra training or the optimizer restart. All scoring used open
development material. The closed exam remained sealed.

A useful next control would freeze the 8K reader and train
only a correction to the position codes beyond 8,191. That
would preserve the original short-input function exactly and
test whether long-position adaptation needs shared weight
changes. Keep the same Dense qualification gate.

## Reproduce

Use the topic environment with the archives in the
[Makefile](Makefile). Set `CACHE` to the absolute F146 stream
directory including training and report data. From this
directory start with a fresh output path on GPU 1.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check admission before training. The combined budget for
preflight, training, scoring and replay is ten GPU minutes.

```sh
make run verify
```
