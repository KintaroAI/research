# vm-00485 · Does visual choice survive rescaling four frames?

**Complete · 2026-12-27** · Source `exp/vm-00485` · [Plan](../tasks/00500-visual-range.md) · [Selection](../dev/visual_range.py) · [Precision](../dev/visual_range_audit.py) · [Scores](../dev/visual_range_score.py) · [Recount](../dev/visual_range_verify.py) · [Reproduce](Makefile)

**Failed the pixel agreement check. All downstream scores are diagnostic only.**
CPU and GPU chose the same pair on all 3,144 clips. Their reconstructions of
rescaled inputs differed by up to **28 gray levels for Original and 32 for
Standard**. The planned limit was three. Both also missed the requirement
for 99.99% of pixels to agree within one level.

The selector used Original on 3,143 clips, including **every cursor board**.
The resulting diagnostic score was **zero of 1,224 exact cursor clips**, down
from 1,224 in [vm484](../00484-visual-choice/README.md). The old forecast scores
stayed at 88.09% for letters and 55.91% for food. The altered inputs were hard
for both pairs to reconstruct. This leaves open which features drove the earlier
success.

[Compare original and rescaled inputs](/home/user/data/research/visual-motor-agent/exp_00485/comparison.html)
· [Watch the 28-second video](/home/user/data/research/visual-motor-agent/exp_00485/videos/forecast.mp4)
· [Precision and histograms](/home/user/data/research/visual-motor-agent/exp_00485/precision.json)
· [Diagnostic scores](/home/user/data/research/visual-motor-agent/exp_00485/summary.json)

![Input transformation, both reconstructions and selected pair, with a failed precision warning](images/forecast.png)

The first two columns show observed and rescaled inputs, including each clip’s
intensity range. The other columns show reconstructions with mean error per
pixel over all four rescaled frames. The examples are fixed in advance, the
same as vm484. The viewer also shows downstream predictions using raw frames.

## What changed

The original four-frame maximum alone separated these sources. We gave the
selector one common intensity range. Within each clip, subtract the darkest
value across all four 64 × 64 frames, multiply by 255, divide by the original
range and round half up. No constant clips occurred. Every transformed clip
reached both 0 and 255.

Both frozen visual pairs reconstructed the transformed clip. The lower sum of
absolute pixel errors won. Original would win ties. The 3,144 clips were in the
same shuffled order as vm484. No task labels or future pixels entered the
decision. **Only the choice used the transformation.** Every resulting forecast
and cursor reconstruction used original raw images. The selected visual pair
stayed fixed for all 24 observations and eight future frames of a forecast.

- **Original** is [vm222](../00222-duration/README.md) vision after 80k updates.
  **Standard** is its [vm437 Clean](../00437-board-vision/README.md) continuation
  after 3k updates. All forecasts use the same [vm241](../00241-discs/README.md)
  predictor at 960k ticks. No weights changed.
- **Chosen** uses the rescaled evidence. **Shuffled** assigns each clip the
  previous choice around the fixed random order. **Raw** is the original vm484
  selector. **Labeled** uses the source to assign Standard to cursor and Original
  to both old worlds after the decisions are locked.

## Which pair won?

Errors below are mean absolute differences in gray levels per pixel. The last
three columns give the range and median of Original error minus Standard error.
Negative means Original won. Flips count changes against Raw.

| Source | Standard choices | Flips | Mean Original | Mean Standard | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 / 896 | 0 | 76.83 | 84.87 | −16.77 | −7.78 | −0.78 |
| Discs | 1 / 1024 | 1 | 90.89 | 93.52 | −5.07 | −2.63 | 0.05 |
| Cursor | 0 / 1224 | 1224 | 88.21 | 91.85 | −5.45 | −3.63 | −1.88 |

The only Standard win was Discs row 928, zero-based, from recording 3003.
Its advantage was 817 / 16,384, about 0.04987 levels per pixel. There were
zero ties on either device.

On raw cursor inputs, mean intensity was 33.35 and the Standard reconstruction
averaged 33.62. Rescaled inputs averaged 12.92. Their Standard reconstructions
averaged **98.60** and Original averaged **94.88**. Both pairs painted much
brighter images than the input. Even the winning reconstruction had high error.
The observed change could reflect how the encoders and decoders handle inputs
outside their familiar range. Removing the peak cue also changed backgrounds
and contrast.

## Why the check failed

The independent CPU path reproduced all transformed input bytes, then applied
both pairs to every clip. Each candidate supplied 51,511,296 reconstructed
pixels. The mean absolute reconstruction error score had to agree within 0.05
gray levels **on every clip**. Both passed that check. Both failed the two
pixel checks. These comparisons include selected and rejected alternatives.

| Pair | Pixels more than one level apart | Within one % | Largest gap | Largest clip score gap |
|---|---:|---:|---:|---:|
| Original | 179753 | 99.6510 | 28 | 0.040283 |
| Standard | 131164 | 99.7454 | 32 | 0.044739 |

The next columns count pixels more than one level apart and show the maximum
difference in each subset. Displayed cases overlap the other two subsets.
The [full counts](/home/user/data/research/visual-motor-agent/exp_00485/precision.json)
include the histogram for every subset and both pairs.

| Pair | Selected count | Max | Rejected count | Max | Displayed count | Max |
|---|---:|---:|---:|---:|---:|---:|
| Original | 178912 | 28 | 841 | 23 | 595 | 9 |
| Standard | 61 | 4 | 131103 | 32 | 238 | 4 |

We halted scoring on the first failed check. After checking both pairs and
confirming identical CPU and GPU choices and tie flags, we kept the failed
thresholds and ran a diagnostic recount on the same saved GPU outputs.
The [initial audit](/home/user/data/research/visual-motor-agent/exp_00485/attempt/)
and [logs](/home/user/data/research/visual-motor-agent/exp_00485/logs/) preserve
the failure. We have not isolated which numerical operation caused it.

## Diagnostic task scores

A counts 14,336 glyphs at +7. Food counts 2,048 solid Discs centers within two
pixels at +8. The task criteria require each forecast to lose less than ten
percentage points against Original, at least 1,163 exact cursor clips and at
least 75% of Standard's improvement over Original on both continuous board errors.
The [vm483](../00483-slow-vision/README.md) references remain fixed. The sharper
vm437 check requires 99% exact cursor clips, edge error at most 10 and at least
99% correct lit commands. The table uses raw cursor reconstructions from vm484's
mixed batches. All cursor clips have four frames.

| Method | A % | Food % | Exact clips | Edge error | Tile error | Edge gain % | Tile gain % | Sharp |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Original | 88.09 | 55.91 | 0 | 160.75 | 54.26 | 0.00 | 0.00 | No |
| Standard | 26.05 | 1.81 | 1224 | 9.40 | 6.02 | 100.00 | 100.00 | Yes |
| Raw | 88.09 | 55.91 | 1224 | 9.40 | 6.02 | 100.00 | 100.00 | Yes |
| Labeled | 88.09 | 55.91 | 1224 | 9.40 | 6.02 | 100.00 | 100.00 | Yes |
| Chosen | 88.09 | 55.91 | 0 | 160.75 | 54.26 | 0.00 | 0.00 | No |
| Shuffled | 88.09 | 55.91 | 1 | 160.65 | 54.23 | 0.07 | 0.07 | No |

Only Raw and Labeled meet both task criteria. Standard, Raw and Labeled
recover all 360 clear, 720 blocked and 144 overlapping cursor layouts. Shuffled
uses Standard on one lit overlap clip, index 1222. Original and Chosen recover
none under the sharp template test. The brightest command was right in all 612
lit clips and there were zero false lights in every method. All 612 lit commands
were below the brightness threshold under Original and Chosen, 611 under
Shuffled and zero under the others.

The single changed Discs choice missed both food targets with either pair.
It cost one correct checkered poison disc (1,262 to 1,261) and changed the area
ratio slightly. For A and food every method except Standard kept all 12,628
and 1,145 original hits, with no losses or gains. Standard kept 3,727 A hits,
lost 8,901 and gained eight. It kept 16 food hits, lost 1,129 and gained 21.

The following controls use the true future reconstruction, the last reconstructed
frame held still, an alternate center that averages near-best shifts, missing
food detections and the ratio of nearby food-like pixels to true area. All
columns except Area are percentages. The last three describe forecasts.
The four methods in the first row agree at the displayed precision.

| Methods | A reconstruction | A still | Food reconstruction | Food still | Food center | Missing | Area |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, Raw, Labeled, Shuffled | 89.57 | 0.15 | 100.00 | 1.03 | 55.62 | 0.93 | 1.04625 |
| Chosen | 89.57 | 0.15 | 100.00 | 1.03 | 55.62 | 0.93 | 1.04573 |
| Standard | 79.99 | 0.38 | 96.48 | 1.12 | 1.51 | 33.50 | 0.56 |

Forecast counts per recording use 3,584 A glyphs and 512 food targets per column.

| Methods | A 1001 | A 3001 | A 3002 | A 3003 | Food 1001 | Food 3001 | Food 3002 | Food 3003 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All except Standard | 3150 | 3159 | 3152 | 3167 | 282 | 270 | 294 | 299 |
| Standard | 947 | 916 | 939 | 933 | 8 | 11 | 11 | 7 |

## Cues that remain

After decisions were locked we compared the ranges of simple measurements on
rescaled clips. The final column marks a cursor range disjoint from both old
worlds. These measurements were never supplied to the selector.

| Statistic | A | Discs | Cursor | Separate |
|---|---:|---:|---:|---|
| Clip mean | 50.55 | 16.65–39.26 | 10.92–14.44 | Yes |
| Population standard deviation | 101.66 | 42.31–76.00 | 19.70–32.65 | Yes |
| Pixels at maximum, % | 19.8242 | 0.0061–0.1953 | 0.3906 | Yes |
| Distinct levels | 2 | 6–10 | 5–7 | No |
| Mean absolute adjacent-frame change | 0–20.92 | 4.25–8.22 | 0–1.41 | No |

There were 512 distinct A clips, 1,024 Discs clips and 1,224 cursor clips.
The rule costs two four-frame reconstructions per decision. Using the raw
cursor board then needs a third reconstruction with the chosen pair. A more
informative next test would keep backgrounds in their familiar intensity
range and vary peak brightness separately. This run gives no evidence about
whether continual learning would protect a changing visual interface.

## Reproduction

From the experiment directory use the vm484 GPU and CPU environments, a fresh
output directory and the vm222, vm241, vm437, vm483 and vm484 archives.

```sh
make test
make run DATA="$HOME/data/research/visual-motor-agent" OUT=/tmp/vm485-reproduce CARD=0
```

The GPU matched all vm484 raw inputs, mixed repaints, errors and choices exactly.
The raw CPU replay agreed within one level on both pairs for the 28 fixed probes
including every displayed case. The [verification script](../dev/visual_range_verify.py)
recounts every arm from raw selected arrays, checks their digests and confirms
the failed status. A successful reproduction should print the precision failure
and label all downstream scores diagnostic. The closed exam remained sealed.
