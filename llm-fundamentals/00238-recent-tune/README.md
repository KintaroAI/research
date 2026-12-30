# F238 · Does the recent-first tree keep its distant names while learning?

**Negative** · [Design](../tasks/00226-recent-tune.md)
· [Driver](../dev/recent_tune.py) · [Training](../dev/fold_train.py)
· [Tests](../dev/test_recent_tune.py) · [Recount](../dev/audit238.py)
· Source `85a16e2d` · `exp/00238`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00238/001_tune/verified.json)

**Recent beat continued Dense on ordinary text and met both
shifted recall targets. It missed scattered far recall by seven
and eight pairs.** The two starts reached 81 and 85 wins against targets of
88 and 93. Opening the entire last layer at test time lifted
scattered far wins to 93 and 107 while costing 13 and 17 shifted
far wins. That diagnostic uses quadratic attention.

## Matched continuation

Give the two [F157](../00157-story-normalized-long/README.md)
Dense checkpoints [F230's Recent reader](../00230-forest-frontier/README.md)
in all four layers. Reuse [F231](../00231-fold-tune/README.md)
Dense and Fold128 controls. Match each start's shuffled TinyStories
bytes, normalization, parameters, all 5,000 updates and every
learning rate. Predict 2 × 8,192 targets per update. Each fit
uses 81,920,000 targets seen in the original training split, with
no repeats within the continuation. Reset AdamW moments, use
betas 0.9 and 0.95, weight decay 0.05, clip the gradient norm
at 1, ramp over 100 steps to 0.00003 and hold. Use BF16 mixed
precision, FP32 weights, loss and tree reductions. There is no
name supervision or full-attention layer during training.

The exact window includes the current causal 128-byte block
and one previous block in layers 1–3, four in the last layer.
Recent and Fold128 spend the same number of additional attention
entries. Recent builds aligned binary groups, then splits the
newest splittable group first until reaching its budget. Each
summary stands for a known number of keys and receives that
many votes through a log-count bias. Rebuild summaries for
each layer and input. Nodes do not persist across updates.

## Checkpoints

Ordinary loss uses 32 held-out 8,192-byte passages. The remaining
columns give strict wins in 128 paired stories per cell. Both
complete name preferences must follow the changed first spelling.
Shift uses a 6,144-byte prefix as in [F227](../00227-fold-placement/README.md).
Scatter uses [F228](../00228-fold-scatter/README.md)
stories with first names distributed over 32 pages. Medium has
256–511 intervening bytes and far has at least 640. All scores
use frozen FP32 inference on the open development probes.

| Seed | Step | Reader | Bits/byte | Shift medium | Shift far | Scatter medium | Scatter far |
|---|---|---|---|---|---|---|---|
| 1461 | 0 | Dense | 0.75948 | 120 | 106 | 122 | 109 |
| 1461 | 0 | Fold128 | 0.78060 | 122 | 83 | 122 | 59 |
| 1461 | 0 | Recent | 0.78093 | 123 | 113 | 123 | 85 |
| 1461 | 500 | Dense | 0.75870 | 122 | 107 | 121 | 109 |
| 1461 | 500 | Fold128 | 0.75656 | 124 | 81 | 123 | 64 |
| 1461 | 500 | Recent | 0.75623 | 124 | 111 | 123 | 88 |
| 1461 | 2,000 | Dense | 0.75928 | 121 | 104 | 121 | 107 |
| 1461 | 2,000 | Fold128 | 0.75612 | 123 | 81 | 122 | 60 |
| 1461 | 2,000 | Recent | 0.75570 | 123 | 108 | 122 | 84 |
| 1461 | 5,000 | Dense | 0.75772 | 121 | 100 | 120 | 101 |
| 1461 | 5,000 | Fold128 | 0.75400 | 123 | 78 | 122 | 52 |
| 1461 | 5,000 | Recent | 0.75349 | 123 | 104 | 122 | 81 |
| 1462 | 0 | Dense | 0.74983 | 119 | 103 | 124 | 114 |
| 1462 | 0 | Fold128 | 0.77727 | 118 | 78 | 122 | 68 |
| 1462 | 0 | Recent | 0.77773 | 117 | 103 | 123 | 87 |
| 1462 | 500 | Dense | 0.74966 | 119 | 104 | 124 | 113 |
| 1462 | 500 | Fold128 | 0.74814 | 123 | 85 | 125 | 64 |
| 1462 | 500 | Recent | 0.74738 | 124 | 106 | 125 | 86 |
| 1462 | 2,000 | Dense | 0.74972 | 120 | 106 | 124 | 113 |
| 1462 | 2,000 | Fold128 | 0.74692 | 123 | 80 | 125 | 69 |
| 1462 | 2,000 | Recent | 0.74637 | 123 | 107 | 125 | 89 |
| 1462 | 5,000 | Dense | 0.74828 | 119 | 105 | 125 | 116 |
| 1462 | 5,000 | Fold128 | 0.74471 | 121 | 81 | 126 | 68 |
| 1462 | 5,000 | Recent | 0.74420 | 121 | 105 | 125 | 85 |

**Recent already led continued Dense on ordinary text after 500
updates.** By 5,000 it led by 0.00422 and 0.00408 bits per byte.
The difference from continued Fold128 was small at 0.00050 and
0.00051 bits per byte. The two readers differed much more on
distant names. Recent beat Fold128 by 26 and 24 shifted far
pairs and by 29 and 17 scattered far pairs.

The distinction between training and the choice of reader matters.
Relative to its own initial state, Recent lost four and two
scattered far pairs. Neither change had a paired interval strictly
below zero. In the shifted far test, 1461 dropped nine pairs
without gaining any and 1462 gained eight while dropping six.
The scattered far target was never met on both starts together.

## Native Recent at 5,000

Require at least 0.005 bits per byte improvement over initial
Recent with a positive lower 95% paired bound. Also require
final loss within +0.030 of both initial and continued Dense.
For each gap retain at least 80% of the larger of those two Dense
paired counts, positive median influence and an absolute gain
on any far cell where initial Recent missed. All requirements
apply to both starts. R / D gives final Recent and final Dense.
Name bits average the cost of the correct spelling. Influence
is the median half change in log odds of the two spellings.

| Seed | Probe | Gap | Required | Initial | Final | Margin | Name bits R / D | Influence R / D |
|---|---|---|---|---|---|---|---|---|
| 1461 | shift | medium | 97 | 123 | 123 | +26 | 2.43 / 2.54 | 11.34 / 10.76 |
| 1461 | shift | far | 85 | 113 | 104 | +19 | 4.96 / 4.99 | 8.25 / 7.81 |
| 1461 | scatter | medium | 98 | 123 | 122 | +24 | 2.71 / 2.83 | 11.80 / 11.25 |
| 1461 | scatter | far | 88 | 85 | 81 | -7 | 5.75 / 4.78 | 6.52 / 7.48 |
| 1462 | shift | medium | 96 | 117 | 121 | +25 | 2.31 / 2.38 | 11.15 / 10.72 |
| 1462 | shift | far | 84 | 103 | 105 | +21 | 4.53 / 4.46 | 7.87 / 7.86 |
| 1462 | scatter | medium | 100 | 123 | 125 | +25 | 2.55 / 2.53 | 11.13 / 11.04 |
| 1462 | scatter | far | 93 | 87 | 85 | -8 | 5.38 / 4.10 | 6.52 / 8.52 |

## Opening only the last layer

Following [F233](../00233-fold-depth/README.md), FullLast changes
only the fourth layer to full causal attention at evaluation.
The first three layers and all weights stay identical. This
quadratic diagnostic cannot change the primary decision. The
last column gives the cost of the correct far spelling for
Shift / Scatter in bits.

| Seed | Step | Reader | Bits/byte | Shift medium | Shift far | Scatter medium | Scatter far | Far bits S / Sc |
|---|---|---|---|---|---|---|---|---|
| 1461 | 0 | Recent | 0.78093 | 123 | 113 | 123 | 85 | 5.08 / 5.88 |
| 1461 | 0 | FullLast | 0.78295 | 118 | 105 | 120 | 102 | 5.11 / 4.66 |
| 1461 | 5000 | Recent | 0.75349 | 123 | 104 | 122 | 81 | 4.96 / 5.75 |
| 1461 | 5000 | FullLast | 0.76365 | 111 | 91 | 118 | 93 | 5.36 / 4.89 |
| 1462 | 0 | Recent | 0.77773 | 117 | 103 | 123 | 87 | 5.11 / 5.68 |
| 1462 | 0 | FullLast | 0.78000 | 116 | 96 | 123 | 107 | 5.18 / 4.42 |
| 1462 | 5000 | Recent | 0.74420 | 121 | 105 | 125 | 85 | 4.53 / 5.38 |
| 1462 | 5000 | FullLast | 0.75707 | 116 | 88 | 118 | 107 | 5.01 / 4.48 |

FullLast met every final **count** threshold. The two far tests
responded in opposite directions, both before and after training.
With the final weights, FullLast gained 23 and 28 scattered far
pairs while losing 11 and six. The same change reduced shifted
far wins by 13 and 17 on balance. FullLast also raised ordinary
loss by 0.01015 and 0.01287 bits per byte. Opening the last layer
helps access some earlier spellings, at a cost even on a task
requiring the same kind of recall.

Compared with FullLast on the original weights, FullLast after
training lost nine scattered far pairs overall on 1461 and broke
even on 1462. A full final layer changes both the keys
available and their softmax competition. Shift and Scatter also
differ in stories and placement. The comparison cannot attribute
the gains to one of those factors.

## Paired changes

The first reader gains and loses these pairs against the second.
The step is 0 or 5k. A higher paired win rate or lower ordinary
loss favors the first reader.

| Seed | Contrast | Shift medium | Shift far | Scatter medium | Scatter far |
|---|---|---|---|---|---|
| 1461 | Recent 5k − Recent 0 | 2 / 2 | 0 / 9 | 0 / 1 | 2 / 6 |
| 1461 | Recent 5k − Dense 5k | 3 / 1 | 8 / 4 | 2 / 0 | 3 / 23 |
| 1461 | Recent 5k − Fold128 5k | 0 / 0 | 27 / 1 | 0 / 0 | 32 / 3 |
| 1461 | FullLast 0 − Recent 0 | 0 / 5 | 5 / 13 | 0 / 3 | 23 / 6 |
| 1461 | FullLast 5k − Recent 5k | 1 / 13 | 5 / 18 | 1 / 5 | 23 / 11 |
| 1461 | FullLast 5k − FullLast 0 | 3 / 10 | 5 / 19 | 0 / 2 | 3 / 12 |
| 1462 | Recent 5k − Recent 0 | 4 / 0 | 8 / 6 | 3 / 1 | 3 / 5 |
| 1462 | Recent 5k − Dense 5k | 2 / 0 | 9 / 9 | 1 / 1 | 0 / 31 |
| 1462 | Recent 5k − Fold128 5k | 0 / 0 | 25 / 1 | 0 / 1 | 19 / 2 |
| 1462 | FullLast 0 − Recent 0 | 1 / 2 | 4 / 11 | 3 / 3 | 23 / 3 |
| 1462 | FullLast 5k − Recent 5k | 1 / 6 | 7 / 24 | 0 / 7 | 28 / 6 |
| 1462 | FullLast 5k − FullLast 0 | 3 / 3 | 7 / 15 | 0 / 5 | 6 / 6 |

Use 5,000 paired bootstrap draws over passages or whole stories,
stratified by page on Scatter. Report changes in bits per byte
and percentage points of paired wins. Intervals describe sampling
over the reused open data for fixed weights.

| Seed | Contrast | Bits/byte [95%] | Shift far pp [95%] | Scatter far pp [95%] |
|---|---|---|---|---|
| 1461 | Recent 5k − Recent 0 | -0.02744 [-0.02906, -0.02586] | -7.03 [-11.72, -3.12] | -3.12 [-7.03, +0.00] |
| 1461 | Recent 5k − Dense 5k | -0.00422 [-0.00470, -0.00376] | +3.12 [-2.34, +8.59] | -15.62 [-21.88, -9.38] |
| 1461 | Recent 5k − Fold128 5k | -0.00050 [-0.00087, -0.00018] | +20.31 [+13.28, +27.34] | +22.66 [+16.41, +28.91] |
| 1461 | FullLast 0 − Recent 0 | +0.00202 [+0.00143, +0.00268] | -6.25 [-12.50, +0.00] | +13.28 [+7.03, +20.31] |
| 1461 | FullLast 5k − Recent 5k | +0.01015 [+0.00929, +0.01108] | -10.16 [-17.19, -3.12] | +9.38 [+2.34, +16.41] |
| 1461 | FullLast 5k − FullLast 0 | -0.01930 [-0.02102, -0.01761] | -10.94 [-17.97, -3.91] | -7.03 [-12.50, -2.34] |
| 1462 | Recent 5k − Recent 0 | -0.03353 [-0.03501, -0.03210] | +1.56 [-3.91, +7.03] | -1.56 [-5.47, +2.34] |
| 1462 | Recent 5k − Dense 5k | -0.00408 [-0.00464, -0.00354] | +0.00 [-6.25, +6.25] | -24.22 [-30.47, -17.97] |
| 1462 | Recent 5k − Fold128 5k | -0.00051 [-0.00085, -0.00015] | +18.75 [+11.72, +25.78] | +13.28 [+7.81, +18.75] |
| 1462 | FullLast 0 − Recent 0 | +0.00227 [+0.00166, +0.00292] | -5.47 [-11.72, +0.00] | +15.62 [+9.38, +21.88] |
| 1462 | FullLast 5k − Recent 5k | +0.01287 [+0.01187, +0.01388] | -13.28 [-21.88, -5.47] | +17.19 [+10.16, +24.22] |
| 1462 | FullLast 5k − FullLast 0 | -0.02293 [-0.02436, -0.02154] | -6.25 [-13.28, +0.78] | +0.00 [-4.69, +4.69] |

## Training cost

One RTX 4090. Training times include updates, checks and checkpoint
saves. They exclude capture and evaluation. Peak MiB are PyTorch
allocations after CUDA graph capture. They depend on cache state
and exclude idle private reservations. Gradient norms precede
clipping. The loss columns use training targets.

| Fit | Seconds | Peak MiB | First 100 BPB | Last 100 BPB | Max grad norm |
|---|---|---|---|---|---|
| 1461-Recent | 122.2 | 247.7 | 0.7696 | 0.7547 | 7.129 |
| 1462-Recent | 122.4 | 284.1 | 0.7645 | 0.7568 | 2.029 |

Recent took about 122 seconds per fit. F231 recorded around
84 seconds for Dense and 226 seconds for Fold128 on this GPU.
Recent took about 46% less time than Fold128 at equal attention
slots, and about 45% more time than Dense. The runs were held at
different times. These measurements describe the implementations
and include backward passes. They cannot predict decoding speed.

## Verification and limits

The exact row order and training bytes matched F231 at both
starts. All source, weight and input hashes passed. All 64 passage
losses and 4,096 paired spelling scores matched F230 and F234
exactly before training. Each initial FullLast cell won at least
96 pairs. A direct full attention check
on the same projected values differed by at most 0.00000122.

BF16 tree outputs and Q/K/V derivatives agreed with explicit FP64
references at both window sizes to maximum relative L₂ errors
of 0.00442 and 0.00432 respectively. Future edits left earlier
logits unchanged. The visible change reached at least 13.06
in each check. Disposable
optimizer checks preceded fresh fits. Independently reloaded models
and alternate reductions reproduced all 24,576 new spelling scores
and 384 passage scores within 0.000001. CPU checks covered archived
references, update records, checkpoints, paired differences,
intervals and the decision.

Two starts, previously seen training text and reused development
probes limit generalization. The closed exam stayed sealed. The
result motivates testing a bounded alternate read in the last
layer against native Recent on both placements. Such a test
would need to charge for all extra reads and count both rescued
and newly lost pairs.

## Reproduce

Use the topic Python environment, the archived references listed
in the [Makefile](Makefile), and the original TinyStories JSON
for the paired inputs. Set `CACHE` to the absolute F146 stream
cache path. Use a fresh output directory and verify admission
before the timed comparison.

```sh
export CUDA_VISIBLE_DEVICES=1 OUT=$(mktemp -d)
make test preflight
```

```sh
timeout 2400 make run verify
```
