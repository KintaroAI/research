# F231 · Can ordinary training rescue Fold128 recall?

**Negative** · [Plan](../tasks/00219-fold-tune.md)
· [Training](../dev/fold_train.py) · [Study](../dev/fold_tune.py)
· [Tests](../dev/test_fold_tune.py) · [Recount](../dev/audit231.py)
· Source `17d2be25` · `exp/00231`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00231/001_tune/verified.json)

**Fold128 beat continued Dense by 0.00372 and 0.00357 bits per
byte after 5,000 updates. It missed all four far recall targets.**
On the scattered stories, changing the first name correctly
changed the second choice in 52 and 68 of 128 cases. Continued
Dense reached 101 and 116. All four medium comparisons passed.

## One change during continuation

Copy both final [F157](../00157-story-normalized-long/README.md)
Dense models. Continue one copy with full causal attention and
the other with [Fold128](../00223-fold-front/README.md). Fold128
keeps the current causal block and one preceding 128-byte block
in the first three layers, four in the last. For older text
it averages keys and values into 128 groups per age band and
adds log group size to the scores. Recompute these groups on
each forward pass. The four layers, 256 channels, query and key
normalization and 3,215,872 trainable weights stay the same.

Continue each reader for 5,000 updates on identical shuffled
TinyStories rows within each start. Each update predicts
2 × 8,192 bytes, or 81,920,000 for the entire fit. The rows come
from the original training split. Each appeared once in F157.
The continuation never repeats a row. Each fit starts fresh
AdamW moments with betas 0.9 and 0.95, weight decay 0.05 and
gradient norm clipping at 1. Ramp linearly to 0.00003 over the
first 100 updates and hold. Use BF16 mixed precision, FP32
weights, normalization statistics, prefix sums and loss.
No changed-name examples or recall labels enter training.

## Ordinary loss and paired names

Measure all checkpoints using the original FP32 inference code.
Bits per byte use 32 ordinary 8,192-byte passages from F223.
Each remaining column counts wins in 128 stories. The reader
must prefer the matching second name under **both** versions
of the earlier spelling. Compare complete names in bits byte by
byte, always predicting from preceding logits. Ties fail.

* Shift uses the [F227](../00227-fold-placement/README.md)
  inputs with a 6,144-byte prefix.
* Scatter uses [F228](../00228-fold-scatter/README.md) with
  different stories and earlier names spread evenly across
  32 pages. Both placements have 256–511 intervening bytes
  for medium and 640 or more for far.

| Seed | Step | Reader | Bits/byte | Shift medium | Shift far | Scatter medium | Scatter far |
|---|---|---|---|---|---|---|---|
| 1461 | 0 | Dense | 0.75948 | 120 | 106 | 122 | 109 |
| 1461 | 0 | Fold128 | 0.78060 | 122 | 83 | 122 | 59 |
| 1461 | 500 | Dense | 0.75870 | 122 | 107 | 121 | 109 |
| 1461 | 500 | Fold128 | 0.75656 | 124 | 81 | 123 | 64 |
| 1461 | 2,000 | Dense | 0.75928 | 121 | 104 | 121 | 107 |
| 1461 | 2,000 | Fold128 | 0.75612 | 123 | 81 | 122 | 60 |
| 1461 | 5,000 | Dense | 0.75772 | 121 | 100 | 120 | 101 |
| 1461 | 5,000 | Fold128 | 0.75400 | 123 | 78 | 122 | 52 |
| 1462 | 0 | Dense | 0.74983 | 119 | 103 | 124 | 114 |
| 1462 | 0 | Fold128 | 0.77727 | 118 | 78 | 122 | 68 |
| 1462 | 500 | Dense | 0.74966 | 119 | 104 | 124 | 113 |
| 1462 | 500 | Fold128 | 0.74814 | 123 | 85 | 125 | 64 |
| 1462 | 2,000 | Dense | 0.74972 | 120 | 106 | 124 | 113 |
| 1462 | 2,000 | Fold128 | 0.74692 | 123 | 80 | 125 | 69 |
| 1462 | 5,000 | Dense | 0.74828 | 119 | 105 | 125 | 116 |
| 1462 | 5,000 | Fold128 | 0.74471 | 121 | 81 | 126 | 68 |

**The loss advantage appeared by step 500.** At that point
scattered far recall rose by five pairs on 1461 and fell by four
on 1462. Neither start cleared the scattered far gate at any
checkpoint. By the end 1461 had lost seven pairs relative to its
own start. On 1462 six gains and six losses left the total unchanged.

The average cost of a correct spelling fell in all four far cells.
So did the cost of the *other* spelling. On scattered 1462,
for example, the correct spelling went from 7.05 to 6.46 bits
and the competing spelling from 11.87 to 11.20. Final Fold128
picked the original name in 122 of those 128 original contexts,
yet it followed both versions on only 68. The paired test isolates
a dependency that ordinary text loss and original-only accuracy
can both miss.

## Final decision at 5,000 updates

Require Fold128 to reach at least 80% of the larger of the two
Dense counts at step 0 and step 5,000, separately for each gap
and placement. Require a positive median half change in log odds
(influence) and an absolute gain on each far cell where the
original Fold128 missed. Name bits measure the cost of the true
spelling averaged over both contexts. F / D gives final Fold128
and final Dense respectively.

| Seed | Probe | Gap | Required | Fold128 | Margin | Name bits F / D | Influence F / D |
|---|---|---|---|---|---|---|---|
| 1461 | shift | medium | 97 | 123 | +26 | 2.45 / 2.54 | 11.34 / 10.76 |
| 1461 | shift | far | 85 | 78 | -7 | 6.18 / 4.99 | 6.03 / 7.81 |
| 1461 | scatter | medium | 98 | 122 | +24 | 2.74 / 2.83 | 11.49 / 11.25 |
| 1461 | scatter | far | 88 | 52 | -36 | 6.81 / 4.78 | 4.50 / 7.48 |
| 1462 | shift | medium | 96 | 121 | +25 | 2.36 / 2.38 | 11.13 / 10.72 |
| 1462 | shift | far | 84 | 81 | -3 | 5.66 / 4.46 | 5.24 / 7.86 |
| 1462 | scatter | medium | 100 | 126 | +26 | 2.63 / 2.53 | 10.81 / 11.04 |
| 1462 | scatter | far | 93 | 68 | -25 | 6.46 / 4.10 | 4.65 / 8.52 |

Require final Fold128 to stay within +0.030 bits per byte of
both Dense references. Negative differences favor final Fold128.

| Seed | vs continued Dense [95%] | vs initial Fold128 [95%] | vs initial Dense |
|---|---|---|---|
| 1461 | -0.00372 [-0.00424, -0.00321] | -0.02661 [-0.02833, -0.02497] | -0.00549 |
| 1462 | -0.00357 [-0.00420, -0.00294] | -0.03256 [-0.03402, -0.03112] | -0.00513 |

For the same stories, count pairs won and lost against final
Dense and initial Fold128. Intervals use 5,000 paired bootstrap
draws over the 32 passages above or 128 stories below, stratified
by page for Scatter. Differences below use percentage points.
These describe sampling over text for fixed models.

| Seed | Probe | Gap | Won / lost vs Dense | pp [95%] | Won / lost vs start | pp [95%] |
|---|---|---|---|---|---|---|
| 1461 | shift | medium | 3 / 1 | +1.56 [-1.56, +4.69] | 2 / 1 | +0.78 [-1.56, +3.91] |
| 1461 | shift | far | 5 / 27 | -17.19 [-25.00, -8.59] | 5 / 10 | -3.91 [-10.16, +1.56] |
| 1461 | scatter | medium | 2 / 0 | +1.56 [+0.00, +3.91] | 0 / 0 | +0.00 [+0.00, +0.00] |
| 1461 | scatter | far | 1 / 50 | -38.28 [-46.09, -30.47] | 3 / 10 | -5.47 [-9.38, -1.56] |
| 1462 | shift | medium | 2 / 0 | +1.56 [+0.00, +3.91] | 3 / 0 | +2.34 [+0.00, +5.47] |
| 1462 | shift | far | 6 / 30 | -18.75 [-27.34, -10.16] | 11 / 8 | +2.34 [-3.91, +8.59] |
| 1462 | scatter | medium | 1 / 0 | +0.78 [+0.00, +2.34] | 4 / 0 | +3.12 [+0.78, +6.25] |
| 1462 | scatter | far | 0 / 48 | -37.50 [-45.31, -29.69] | 6 / 6 | +0.00 [-4.69, +4.69] |

## Training cost

Use one RTX 4090 in table order. Times include updates, checks and
checkpoint saves. Exclude graph capture and evaluation. Peak MiB
measure allocated GPU memory during training, including resident
batches and weights. The last three columns use the training
stream, with gradient norms measured before clipping.

| Fit | Seconds | Peak MiB | First 100 BPB | Last 100 BPB | Max grad norm |
|---|---|---|---|---|---|
| 1461-Dense | 84.1 | 211.4 | 0.7646 | 0.7591 | 12.055 |
| 1461-Fold128 | 225.5 | 345.1 | 0.7697 | 0.7551 | 4.938 |
| 1462-Fold128 | 225.6 | 361.3 | 0.7655 | 0.7575 | 1.402 |
| 1462-Dense | 84.1 | 304.3 | 0.7570 | 0.7611 | 2.368 |

**Fold128 training took 2.68 times as long as Dense.** F227's
faster FP32 prompt processing did not predict BF16 training
speed. The compressed implementation packs means and uses an
additive mask. Dense can use causal Flash attention directly.
Training also includes backward passes. This comparison cannot
attribute the slowdown to a single operation. The peak statistic
comes from the PyTorch allocator after graph capture and depends
on resident caches and fit order. It omits private pool reservations
that are idle when measured. Do not use it to size a training GPU.

## Verification and limits

The held-out stream, both sets of paired stories and training
split matched their original hashes. No continuation row
matched a held-out report row. Both story selections exclude
source documents from the original training shards. At step
zero all 128 archived passage losses and all 8,192 paired
candidate scores matched exactly, including the Scatter scores
from a different GPU. The initial Dense model won at least 103
pairs in each cell.

The BF16 attention output and separate query, key and value
derivatives agreed with direct FP64 calculations at both window
sizes to relative L₂ error at most 0.005116 and
0.004671 respectively. Future edits left earlier logits
unchanged. The maximum change across logits at the edited
position reached at least 12.375 in each check. Four disposable
24-step checks ran before admission. All fits restarted from
the original checkpoints. Reloaded weights and independent
likelihood reductions reproduced all 32,768 spelling scores
and 512 passage losses within 0.000001. The CPU audit checked
training records, saved states, intervals, gains and decisions.

These four fits use two initializations, short continuations on
previously seen text and reused open probes. The closed exam
stayed sealed. The
test cannot say whether a longer run, training from scratch or
explicit retrieval supervision would help. A useful next comparison
is to hold these batches and checks fixed and change which older
positions retain high resolution.

## Reproduce

Use the topic Python environment and archived dependencies from
the [Makefile](Makefile). Set `CACHE` to the absolute path of the
original F146 byte streams and supply the JSON source shards
used for both story fixtures. From this directory, choose a new
output path and inspect setup before the timed comparison.

```sh
export CUDA_VISIBLE_DEVICES=1 OUT=$(mktemp -d)
make test preflight
```

```sh
timeout 2400 make run verify
```
