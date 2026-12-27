# vm-00482 · Can changing vision break a frozen predictor?

**Complete · 2026-12-27** · Source `exp/vm-00482` · [Plan](../tasks/00497-vision-drift.md) · [Inference](../dev/vision_drift.py) · [Scores](../dev/vision_drift_score.py) · [Audit](../dev/vision_drift_verify.py) · [Reproduce](Makefile)

**Yes. With the same Transformer, food prediction fell from 55.91% to 1.61% after just
500 cursor updates to vision.** When given the correct future, that new encoder and
decoder still located 96.97% of food discs, down from 100%. The 3.03-point drop missed
our two-point tolerance for preserved recognition. Letter forecasts fell from 88.09%
to 53.53%. By 20,000 visual updates both forecasts and reconstructions had deteriorated
on both worlds. **No intact new pair met the preservation criterion on either task.**

[Compare forecasts and reconstructions](/home/user/data/research/visual-motor-agent/exp_00482/comparison.html)
· [Watch the 30-second video](/home/user/data/research/visual-motor-agent/exp_00482/videos/forecast.mp4)
· [Full scores](/home/user/data/research/visual-motor-agent/exp_00482/summary.json)
· [Matched targets](/home/user/data/research/visual-motor-agent/exp_00482/outcomes.npz)

![Letters at +7 and Discs at +8 after 500 visual updates, recording 1001](images/forecast.png)

## What changed

We used three existing archives. **No training took place in this experiment.**

- [vm-00241](../00241-discs/README.md) had already learned letter rule A and moving Discs
  with one Transformer at tick 960,000. It predicts eight frames from 24 observations.
  A rotates 16 letters one position along a ring every seven ticks.
- The predictor had always used the [vm-00222](../00222-duration/README.md) encoder and
  decoder trained for 80,000 updates on a balanced mix of Breakout, Discs and text.
  Every four grayscale 64 × 64 frames form one 4 × 4 grid with 64 channels.
- [vm-00437 Clean](../00437-board-vision/README.md) started with that exact vision pair.
  It updated both halves on clean cursor boards in batches of 48, without letters or
  moving discs. It also changed the reconstruction objective and started a fresh optimizer.

For each saved point we used the newer encoder alone, the newer decoder alone and both.
All ten combinations share one predictor. The forecast encodes only the 24 real past
frames. The predictor adds two predicted changes to the latest code. **Reconstruction**
encodes and decodes the eight real future frames separately, without the predictor.
**Still** holds the latest reconstructed observation. Neither control supplies future
information to the forecast.

The primary comparison uses both newer halves at 20,000 updates. A loss of at least ten
percentage points in forecast accuracy counts as substantial. A loss of at most two points
in recognition on the correct future would separate that failure from a major drop in
recognition as measured here. At 20,000, A lost 88.07 points in forecasting and 89.05 in
reconstruction. Food lost 55.47 and 46.97 points respectively. Both forecast losses were
substantial. Neither met the second condition.

## Letter shifts

The open probe has 128 grids at seven ages, giving 896 pages or 14,336 target cells.
Every cell changes by +7. A correct letter must win against the whole printed alphabet
and blank. A clear hit also has pixel RMSE within 20% of ink contrast. Pages count all
16 predictions correct. Raw copying scored zero and the real answer scored 100%.
All columns except Pages are percentages. Clear and Pages refer to the forecast.

| Changed components and updates | Forecast | Reconstruction | Still | Clear | Pages |
|---|---:|---:|---:|---:|---:|
| Original | 88.09 | 89.57 | 0.15 | 86.10 | 761 |
| Encoder 500 | 55.43 | 87.60 | 0.14 | 50.24 | 283 |
| Decoder 500 | 88.16 | 90.06 | 0.12 | 79.65 | 713 |
| Both 500 | 53.53 | 85.74 | 0.13 | 32.39 | 157 |
| Encoder 3,000 | 29.07 | 80.66 | 0.10 | 16.27 | 0 |
| Decoder 3,000 | 87.72 | 89.47 | 0.15 | 65.86 | 698 |
| Both 3,000 | 26.05 | 79.99 | 0.38 | 1.09 | 0 |
| Encoder 20,000 | 0.01 | 2.14 | 0.33 | 0.00 | 0 |
| Decoder 20,000 | 16.15 | 14.29 | 0.11 | 0.00 | 0 |
| Both 20,000 | 0.02 | 0.52 | 1.07 | 0.00 | 0 |

Replacing the encoder alone already cost 32.65 forecast points after 500 updates.
Replacing the decoder alone crossed the ten-point threshold only at 20,000. The
**mixed pair at 500 with the old decoder** narrowly met the recognition condition.
Its optical loss was 282/14,336 or 1.967 points. Five more lost letters would put it
over two points. Omitting recording 1001 gives 222/10,752, or 2.065 points. This is
a borderline result. Ages on the same grid are correlated.

## Moving Discs

Each open recording supplies 256 histories with two solid food discs and two checkered
poison discs per target frame. This gives 2,048 targets per kind at +8. The [reader](../dev/wm_measures.py)
uses the true shape and searches within eight pixels on each axis of the true position.
A hit needs a positive match within two pixels. Missing means no positive local match.
An object detected too far away is neither a hit nor missing. Raw copying got 22 food
centers right (1.07%). The true image got all 2,048.

The [center rule](../dev/twins.py) averages nearly optimal shifts to reduce the advantage
of an oversized prediction. It can also add hits. For the decoder-only swap at 3,000,
it found 904 hits versus the original reader's 889. Area is the mean ratio of nearby food-colored pixels to
the true disc's area. All other entries are percentages. The first six numeric columns
concern food. Missing, Center, Area and the two poison columns concern forecasts.

| Change | Forecast | Reconstruction | Still | Missing | Center | Area | Poison | Poison missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 55.91 | 100.00 | 1.03 | 0.93 | 55.62 | 1.05 | 61.62 | 1.07 |
| Encoder 500 | 0.05 | 66.06 | 0.63 | 96.19 | 0.05 | 0.30 | 7.03 | 45.90 |
| Decoder 500 | 48.10 | 99.90 | 1.17 | 0.24 | 47.80 | 1.16 | 55.66 | 0.29 |
| Both 500 | 1.61 | 96.97 | 1.17 | 34.28 | 1.61 | 0.54 | 11.47 | 19.48 |
| Encoder 3,000 | 0.24 | 18.65 | 0.24 | 86.72 | 0.24 | 0.36 | 14.55 | 30.47 |
| Decoder 3,000 | 43.41 | 99.07 | 1.17 | 0.29 | 44.14 | 1.07 | 51.17 | 0.73 |
| Both 3,000 | 1.81 | 96.48 | 1.12 | 33.50 | 1.51 | 0.56 | 14.06 | 13.33 |
| Encoder 20,000 | 0.34 | 95.80 | 1.03 | 75.10 | 0.29 | 0.43 | 3.86 | 2.88 |
| Decoder 20,000 | 21.78 | 57.52 | 0.83 | 6.20 | 20.80 | 0.70 | 22.22 | 33.69 |
| Both 20,000 | 0.44 | 53.03 | 1.17 | 72.61 | 0.39 | 0.45 | 4.05 | 19.38 |

The newer encoder alone cost more than 55 forecast points at every check. The newer
decoder alone first crossed ten points at 3,000. **With only the decoder changed at
3,000**, forecasts lost 12.50 points while reconstruction lost 0.93. Every recording
lost food hits in that comparison. This mixed combination met both conditions. It shows
that a decoder can still handle real encoded frames while becoming less useful for
predicted codes.

The two halves interact. At 500 updates, replacing only the encoder located 66.06% of
food centers in reconstructions. Using its matching new decoder raised this to 96.97%.
Prediction stayed near the still baseline. A center hit on a reconstructed real clip
does not guarantee that the motion cues needed to predict the future survived.

## Which answers survived?

Entries give retained / lost / newly correct targets for both changed components versus
the original, matching forecasts to forecasts and reconstructions to reconstructions.
An isolated gain on a previously missed target can accompany a large net loss.

| Task and updates | Forecast | Reconstruction |
|---|---:|---:|
| A 500 | 7,671 / 4,957 / 3 | 12,043 / 798 / 248 |
| A 3,000 | 3,727 / 8,901 / 8 | 11,307 / 1,534 / 160 |
| A 20,000 | 2 / 12,626 / 1 | 71 / 12,770 / 4 |
| Food 500 | 13 / 1,132 / 20 | 1,986 / 62 / 0 |
| Food 3,000 | 16 / 1,129 / 21 | 1,976 / 72 / 0 |
| Food 20,000 | 2 / 1,143 / 7 | 1,086 / 962 / 0 |

## Scope and next step

The predictor weights remained exactly equal. Restoring the original interface restores
access to the original forecasts. This demonstrates a second way a skill can disappear
from behavior. [vm-00241](../00241-discs/README.md) and [vm-00243](../00243-reverse-gap/README.md)
also lost skills with vision frozen. This one trajectory cannot attribute those losses to
vision, quantify the contribution of visual changes in a jointly learning system or show
how much is due to the new objective. It provides a reason to test the
[matched frozen versus live continuations](../ARCHITECTURE.md#deferred-test-of-forgetting-with-frozen-and-live-vision-2026-12-20)
with the predictor learning in both.

## Verification and reproduction

Use the project CPU Python and CUDA PyTorch environments, the input archives named in
[config.json](/home/user/data/research/visual-motor-agent/exp_00482/config.json) and a fresh
output path. From this directory run the following.

```bash
make test
make run CARD=0 OUT=/tmp/vm482-copy
```

We used one RTX 3090. The original +7 and +8 forecast and optical pixels reproduced
vm241 exactly. The CPU audit replayed the four displayed cases plus four additional
endpoints per world and combination within one gray level. It re-read all glyphs,
evaluated the disc templates by direct integer sums over all 289 offsets and verified
paired counts and verdicts. The only probes were 1001, 3001, 3002 and 3003. The closed
exam stayed sealed. The [viewer and video](../dev/vision_drift_media.py) always use the
first row of each recording. For A that is age zero, the hardest age for the original
predictor. Scores cover all seven ages.
