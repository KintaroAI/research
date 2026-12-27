# ts-00034 · Can a motion example steer the next position forecast?

**Complete · 2026-12-27** · Source `exp/ts-00034` · [Plan](../tasks/00008-cue-motion.md) · [Model](../dev/cue_motion.py) · [Audit](../dev/check_cue_motion.py) · [Reproduce](Makefile)

**Changing the example redirected the same frozen predictor on 765 of 768 scenes
at 60° separation and all 768 at 120°.** Reversing only the two gains made the
forecast follow the other disc on 3,070 of 3,072 wide-angle requests.

**At 15° and 30° it missed every time.** The correct disc got more weight on
all 3,072 narrow-angle requests. Even so, averaging two distant positions
put the forecast between the discs. Directly selecting the requested disc
gave a hit every time at all four separations.

[Switch the examples and gains](/home/user/data/research/thalamus-sorter/exp_00034/001_cue_motion/comparison.html)
· [Scores and gates](/home/user/data/research/thalamus-sorter/exp_00034/001_cue_motion/summary.json)
· [Pixels, weights and forecasts](/home/user/data/research/thalamus-sorter/exp_00034/001_cue_motion/evidence.npz)

## Try one scene

In the viewer, choose 30°, scene 1, as drawn. For the first request the left
disc gets 74.4% of the incoming gain. The predictor puts the center at
(23.67, 8.78). The actual next center is (17.32, 6.53). Choosing the left side
directly gives (17.21, 6.51), well inside the one-pixel tolerance.

Now choose 60° and compare the two requests. The example changes from 21.25°
to 61.25° while the scene stays fixed. The left disc gets 98.1% of the gain
on the first request. The right disc gets 98.1% on the second. Both forecasts
hit. **Reverse gains** exchanges only the weights after the similarity calculation.

## What the model learned

One receiver sees a two-frame 24 × 24 patch. At each of 81 integer offsets
from −4 to +4 in both directions, sum the product of the previous pixels and
the shifted current pixels. Normalize these 81 sums to unit length. This is
the local motion feature. The current intensity centroid gives position.

A shared 2 × 81 matrix learned to turn the feature into a displacement.
It started at zero. On each of 512 single-disc examples, the target was
the change between the current and next centroids read from pixels. Add
0.25 times the outer product of the two-component prediction error and the
feature. No simulator position, direction or target identity entered fitting.
The eight training directions were multiples of 45°. After freezing all
162 coefficients, the model hit **128 of 128** fresh single-disc targets at
those directions, with mean error 0.185 pixels. The gate required at least 95%.

On each two-disc test, the shared matrix estimated motion for the example
and both windows. Compare each window to the example by cosine similarity
of the estimated displacements. Multiply by 12 and take a two-way softmax.
Those two gains control how much each window contributes to the pooled
position and feature. The predictor gets just those sums. It adds the
displacement predicted from the pooled feature to the pooled position.

The window boundaries, centroids, lag products, cosine match and gain rule
were supplied. The learned part was a local motion predictor. This is a
test of whether those components can steer a forecast. It does not
demonstrate discovery of objects, a learned attention rule or a biological
mechanism.

## Test and decisions

One seed, 34001. The first direction was 11.25° plus a multiple of 15°.
The second differed by 15°, 30°, 60° or 120°. Each example was one sixth
of that separation from the requested disc toward the other. None of these
directions appeared during fitting. The example's location, speed and
brightness were sampled independently. The two discs shared brightness.

Each gap has 24 base headings and 16 placements per base. We exchanged
the two windows, translating each trajectory without changing its direction.
That gives 768 scenes, with paired arrangements sharing the same underlying
examples. Each scene has two requests in randomized order. Every request
starts fresh. The model cannot adapt between them. A hit means the forecast
center lies within one pixel of the requested next physical center.

The target received more gain on **every one of the 6,144 requests**.
First and Both count scenes out of 768. Hits and Other count requests out
of 1,536. Other uses reversed gains and scores against the opposite target.
Error is the mean forecast distance in pixels before reversing the gains.

| Gap | Mean target gain | First | Hits | Both | Error | Other after reversal |
|---|---:|---:|---:|---:|---:|---:|
| 15° | 56.87% | 0 | 0 | 0 | 10.59 | 0 |
| 30° | 74.69% | 0 | 0 | 0 | 6.21 | 0 |
| 60° | 98.34% | 766 | 1533 | 765 | 0.43 | 1534 |
| 120° | 99.9998% | 768 | 1536 | 768 | 0.18 | 1536 |

The motion estimate for the preceding example was accurate even at small
separations. Midpoint uses a third example exactly halfway between the two
directions. It has no single correct target. Imbalance measures the mean
absolute difference between the left and right gains in percentage points.

| Gap | Mean cue angle error | 95th percentile | Midpoint imbalance |
|---|---:|---:|---:|
| 15° | 0.72° | 1.79° | 2.05 |
| 30° | 0.72° | 1.75° | 3.83 |
| 60° | 0.74° | 1.75° | 7.80 |
| 120° | 0.72° | 1.80° | 16.75 |

### Controls

The table counts scenes where **both** requests hit the intended disc.
All rows share the same 768 scenes per column.

| Rule | 15° | 30° | 60° | 120° |
|---|---:|---:|---:|---:|
| Learned displacement match | 0 | 0 | 765 | 768 |
| Reversed gains | 0 | 0 | 0 | 0 |
| Equal gains | 0 | 0 | 0 | 0 |
| Shuffled examples | 0 | 0 | 32 | 144 |
| Raw two-frame patch cosine | 12 | 2 | 12 | 12 |
| Unprojected lag-product cosine | 0 | 0 | 125 | 745 |
| Correct window supplied | 768 | 768 | 768 | 768 |
| Hold correct window's last center | 0 | 0 | 0 | 0 |

Shuffling moves each pair of examples to another placement at the same gap.
The raw-pixel and lag-product controls change only the similarity calculation.
Both retain the trained predictor. At 60° the unprojected lag match already
favored the requested disc on 1,532 of 1,536 requests. Its mean target gain
of 92.32% still left enough weight on the other disc to miss often. At
120° the lag match nearly caught up.

Both wide angles passed the planned requirements separately. Direct
forecasting and higher target gain both scored 100%, above 97% and 95%.
Paired success exceeded 85%, beating shuffled examples by 95.44 and
81.25 percentage points, respectively, and equal gains by more than
99 points. The required margins were 30 and 60 points. Reversal sent
over 99% of forecasts to the other disc and zero to the original target,
meeting the 85% minimum and 10% maximum. Mean target gain weakened by
43.13 points from 120° to 15°, exceeding the ten-point requirement.

## Why the narrow requests failed

Because the final map is linear, forecasting from the two weighted inputs
equals averaging the two separate next-center forecasts. At 30° the two true
centers were 24.52 pixels apart on average. The weaker input pulled the
forecast 6.21 pixels away from the requested side's direct forecast on
average. Even the worst direct error at that gap was below 0.42 pixels.
The position average explains the misses despite correct relative ordering.

This is one synthetic run with constant speeds, separate windows and no
occlusions. At larger angular separations the fixed softmax becomes
sensitive enough that an exactly ambiguous cue still produces noticeably
unequal gains. A useful follow-up would compare selecting the larger gain
against blending, then perturb the cue direction to see when a confident
choice becomes unreliable.

## Reproduction

Run from this directory with the topic's Python environment. The original
used Python 3.12.3 and NumPy 2.2.6 with one CPU thread.

```sh
make test
make verify
make run OUT=/tmp/ts34-copy
make verify OUT=/tmp/ts34-copy
```

The default verification reproduces all output bytes from the same seed.
A separate [recount](../dev/check_cue_motion.py) redraws the trajectories,
recomputes offset products by sliding windows, repeats the updates,
predicts each side separately and combines the results after prediction.
It verifies all counts and compares the [offline viewer](../dev/cue_motion.html.in)
with the saved pixels and per-query outcomes. The [tests](../dev/test_cue_motion.py)
also check offsets, cue isolation, input shape, thresholds and raster encoding.
