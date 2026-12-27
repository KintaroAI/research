# vm-00484 · Can four observed frames choose compatible vision?

**Complete · 2026-12-27** · Source `exp/vm-00484` · [Plan](../tasks/00499-visual-choice.md) · [Decision](../dev/visual_choice.py) · [Scores](../dev/visual_choice_score.py) · [Check](../dev/visual_choice_verify.py) · [Reproduce](Makefile)

**Yes on these inputs.** The pair with the lower reconstruction error matched
the source-labeled choice on all 3,144 examples. This preserved the original
**88.09% letter and 55.91% food forecasts** and recovered **1,224 of 1,224**
cursor layouts. Shuffling the same decisions reduced those scores to 62.12%,
35.30% and 454 layouts.

**This was an easy separation.** Maximum brightness alone distinguishes all three
worlds here. The rule used reconstruction error. It still needs a test with
overlapping visual statistics. We kept two existing visual pairs and one frozen
predictor. No weights changed. An extra CPU check found 30 two-level pixel
differences on rejected alternatives. Every selected repaint, displayed example
and fixed replay probe met the planned one-level tolerance.

[Inspect the choices offline](/home/user/data/research/visual-motor-agent/exp_00484/comparison.html)
· [Watch the 28-second video](/home/user/data/research/visual-motor-agent/exp_00484/videos/forecast.mp4)
· [Scores](/home/user/data/research/visual-motor-agent/exp_00484/summary.json)
· [Decisions](/home/user/data/research/visual-motor-agent/exp_00484/routing.npz)

![Forecasts, cursor reconstructions and controls for recording 1001 and cursor example 792](images/forecast.png)

Images show one example per row. Numbers pool all open cases. Letters start at
display age zero, the original model's hardest age. The cursor test measures
reconstruction on a separate observed clip. It does not test cursor play.

## The decision

[vm483](../00483-slow-vision/README.md) found that slowing visual updates left a
trade-off between preserving forecasts and sharpening boards. This time we kept
the [original vision](../00222-duration/README.md) at 80,000 updates and its
[Standard continuation](../00437-board-vision/README.md) at 3,000 Clean updates.
Both use the same four-frame encoder and decoder architecture.

Each input contributed only the latest four observed 64 × 64 grayscale frames.
We mixed them in a fixed random order (NumPy seed 48401), reconstructed them with
both pairs and summed absolute errors over the 16,384 gray bytes. The lower
error won. Ties would favor Original. Neither world ID, history length nor any
future image entered the choice. The selection stayed fixed across each
24-frame forecast history and all eight future frames. The [vm241](../00241-discs/README.md)
predictor at 960,000 ticks was the same throughout. We reused the vm483
forecast outputs for the selected pair. For cursor the selected four-frame
reconstruction itself was the output.

**Shuffled** shifts the choice bits by one position around the mixed order
before restoring the original order. It preserves the number of times each
pair runs. This is an offline comparison. **Labeled** uses the source after
the decisions are locked. It assigns Original to A and Discs, Standard to
cursor. It measures what identifying the source would achieve.

## Evidence for each choice

The first three count columns show how often each method used Standard.
A measures the correct glyph at +7 over 14,336 targets. Food measures solid
Discs centers within two pixels at +8 over 2,048 targets. A pass requires
each forecast to lose less than ten percentage points against Original and
the cursor criteria below to pass at the same time.

| Choice | A / 896 | Discs / 1,024 | Cursor / 1,224 | A % | Food % | Exact clips | Joint pass |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 0 | 0 | 0 | 88.09 | 55.91 | 0 | No |
| Standard | 896 | 1024 | 1224 | 26.05 | 1.81 | 1224 | No |
| Chosen | 0 | 0 | 1224 | 88.09 | 55.91 | 1224 | Yes |
| Shuffled | 376 | 394 | 454 | 62.12 | 35.30 | 454 | No |
| Labeled | 0 | 0 | 1224 | 88.09 | 55.91 | 1224 | Yes |

For readability the routing errors below are per pixel. The signed difference
is Original minus Standard, so negative favors Original. No ties occurred.
The smallest absolute difference was 10.322 gray levels per pixel.

| Input | Mean Original | Mean Standard | Minimum difference | Median | Maximum |
|---|---:|---:|---:|---:|---:|
| A | 8.84 | 31.06 | −26.26 | −24.76 | −12.47 |
| Discs | 4.43 | 16.79 | −14.89 | −12.32 | −10.69 |
| Cursor | 13.08 | 1.01 | 10.32 | 11.96 | 13.64 |

## Board fidelity

The primary cursor test requires at least 1,163 exact clips and at least 75%
of the archived Standard improvement over Original in both board-edge and
occupied-tile mean absolute error. This gives error limits of 47.242 and
18.081 rounded to three decimals. The independent vm437 sharpness test
requires at least 99% exact clips, edge error at most 10 and at least 99%
of lit commands read correctly. Standard passes this on its own.

The table uses actual outputs from the mixed input batches. Group counts
require the sharp templates to recover every tile in all four frames.
Clear and blocked boards have separate objects with zero or one obstacle.
Overlap boards have the cursor on the goal and one obstacle.

| Choice | Edge error | Tile error | Edge gain % | Tile gain % | Clear / 360 | Blocked / 720 | Overlap / 144 | Sharp |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Original | 160.75 | 54.26 | 0.00 | 0.00 | 0 | 0 | 0 | No |
| Standard | 9.40 | 6.02 | 100.00 | 100.00 | 360 | 720 | 144 | Yes |
| Chosen | 9.40 | 6.02 | 100.00 | 100.00 | 360 | 720 | 144 | Yes |
| Shuffled | 104.55 | 36.45 | 37.14 | 36.93 | 131 | 261 | 62 | No |
| Labeled | 9.40 | 6.02 | 100.00 | 100.00 | 360 | 720 | 144 | Yes |

All five choices got 612 of 612 brightest-square commands correct with zero
false lights. Original's lit square fell below the brightness threshold in all
612 cases and Shuffled's in 371. The other three had no such misses. A zero
exact-layout score for Original indicates a mismatch with sharp templates.
It does not imply that every object was invisible.

## Old-world checks

Reconstruction gives the visual pair the true future, after the decision.
Still holds the latest reconstructed observation. The [center check](../dev/twins.py)
averages nearly optimal shifts and can give a higher or lower score than the
best template. Missing means no positive local match. Area compares nearby
food-like pixels with the real disc area. All columns except Area are
percentages. Center, Missing and Area refer to food forecasts.

| Choice | A forecast | A reconstruction | A still | Food forecast | Food reconstruction | Food still | Center | Missing | Area |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 88.09 | 89.57 | 0.15 | 55.91 | 100.00 | 1.03 | 55.62 | 0.93 | 1.05 |
| Standard | 26.05 | 79.99 | 0.38 | 1.81 | 96.48 | 1.12 | 1.51 | 33.50 | 0.56 |
| Chosen | 88.09 | 89.57 | 0.15 | 55.91 | 100.00 | 1.03 | 55.62 | 0.93 | 1.05 |
| Shuffled | 62.12 | 85.88 | 0.27 | 35.30 | 98.68 | 1.12 | 35.16 | 13.72 | 0.86 |
| Labeled | 88.09 | 89.57 | 0.15 | 55.91 | 100.00 | 1.03 | 55.62 | 0.93 | 1.05 |

Paired changes track each forecast target relative to Original.

| Choice | A kept | A lost | A gained | Food kept | Food lost | Food gained |
|---|---:|---:|---:|---:|---:|---:|
| Original | 12628 | 0 | 0 | 1145 | 0 | 0 |
| Standard | 3727 | 8901 | 8 | 16 | 1129 | 21 |
| Chosen | 12628 | 0 | 0 | 1145 | 0 | 0 |
| Shuffled | 8901 | 3727 | 5 | 715 | 430 | 8 |
| Labeled | 12628 | 0 | 0 | 1145 | 0 | 0 |

Forecast hits by open recording use 3,584 glyphs or 512 food targets per column.

| Choice | A 1001 | A 3001 | A 3002 | A 3003 | Food 1001 | Food 3001 | Food 3002 | Food 3003 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 3150 | 3159 | 3152 | 3167 | 282 | 270 | 294 | 299 |
| Standard | 947 | 916 | 939 | 933 | 8 | 11 | 11 | 7 |
| Chosen | 3150 | 3159 | 3152 | 3167 | 282 | 270 | 294 | 299 |
| Shuffled | 2264 | 2209 | 2263 | 2170 | 181 | 153 | 198 | 191 |
| Labeled | 3150 | 3159 | 3152 | 3167 | 282 | 270 | 294 | 299 |

## Where the evidence stops

Peak pixel values were 246 on every cursor input, 225 on every A input
and 118–180 on Discs. These ranges were checked after decisions were locked.
They make visual identity easy to recover even without any learned features.
The 896 letter histories also contain only 512 distinct four-frame inputs.
In 512 histories all four final images are identical. All cursor boards
stay still, while the 612 lit clips have changing command patterns.

The experiment adds a second visual pair, 1,414,148 FP32 parameters or
5.39 MiB of weights. A selection requires both pairs to reconstruct four
frames. A deployed forecast can then use just one predictor and a single
selected pair. We measured no latency benefit. The probe still specifies
whether to reconstruct a cursor board or forecast a moving world.

A harder next comparison would equalize the visible intensity ranges and
test the same rule without fitting any new thresholds. This run leaves open
what happens with two similar worlds or with continuing updates to either pair.

## Verification and precision

- The first run halted when a four-frame batch disagreed with the archived
  A still by one level on 57,829 pixels. vm483 used batches of 384 independent
  four-frame inputs to encode 64 histories, versus 64 clips per full decision
  batch here. A second check halted on a larger cross-batch difference.
  The decision procedure stayed fixed throughout. All three locked decision
  files, including both error sums, were byte-identical (SHA-256 starts
  `9f802169`). No scores entered either check.
- After locking decisions, a separate replay used the original batch shapes,
  with zero padding for unavailable earlier clips. It reproduced the archived
  still endpoints and cursor outputs byte for byte for both pairs. Changing
  neighboring inputs in the mixed batch left each retained output unchanged.
  The additional padded-versus-mixed comparison found 13 two-level differences
  on Standard Discs in the first three observed frames. All 3,144 choices
  stayed identical. The largest margin change was 0.01178 gray levels per pixel.
- The independent CPU replay matched every decision. All chosen four-frame
  reconstructions, both alternatives on the 28 fixed probes, every displayed
  example and sampled forecast endpoints met the one-level tolerance.
  **The extra test over both alternatives on every observation failed that
  tolerance.** Of 51,511,296 Standard pixels, 30 differed by two levels.
  They came from 20 rejected Discs clips, with 4, 22, 4 and 0 pixels across
  their four frames. Original stayed within one level throughout.
- The [audit](../dev/visual_choice_verify.py) recounts all scores directly
  from the selected arrays. Edge and tile errors from the decision batches
  differ from the archived outputs by less than 0.00003. All reported
  exact-clip counts and both sets of decisions are identical. The summary
  preserves both results under `mixed_cursor` and `cursor`, respectively.

## Reproduction

Use the vm483 GPU and CPU environments, the experiment tag, and the original
vm222, vm241, vm437 and vm483 archives in `~/data/research/visual-motor-agent/`.
From this directory, specify a fresh output directory.

```sh
make test
make run DATA="$HOME/data/research/visual-motor-agent" OUT=/tmp/vm484-reproduce CARD=0
```

The [viewer source](../dev/visual_choice_media.py) uses the same first examples
per recording and cursor clips 792, 1152, 180 and 612 as vm483. See the
[precision checks](/home/user/data/research/visual-motor-agent/exp_00484/parity/)
and [logs](/home/user/data/research/visual-motor-agent/exp_00484/logs/).
Only the open probes were used. The closed exam stayed sealed.
