# Task 00498 · Can slower vision updates preserve old predictions while sharpening a new world?

[vm482](../00482-vision-drift/README.md) froze the vm241 predictor. After 500
steps of cursor adaptation at the [vm437 Clean](../00437-board-vision/README.md)
rate, even the matched pair of visual modules cost over 30 percentage points
on each old forecast. A lower rate could protect both skills, or merely delay
the loss until the cursor gains arrive.

## One change

Make two fresh copies of [vm222](../00222-duration/README.md) vision at 80k.
Run Clean with lr 0.00003 and 0.000003, respectively 0.1 and 0.01 of 0.0003.
Reuse vm437's fresh fused AdamW, batch 48, precision, fixed texture bank, loss,
seed 45201 and the first batches of the original 20k schedule. Update both
visual modules. No replay of old worlds, predictor training or mixed visual
pairs. Reuse original and 1× Clean weights at 500 and 3,000. Before training,
check archived inputs, schedules, environment and initial weights. Require
identical clean reconstructions to vm437 and endpoint pixels to vm482 for
all three controls. Halt for any mismatch.

Test each new rate at 500 steps. Stop that rate if either old forecast loses
at least 30 percentage points overall and at least 20 points in each of the
four open recordings for that same forecast. Otherwise continue to 3,000
without restarting the optimizer. Give stopped arms no extrapolated scores.
No more checkpoints, seeds or new arms.

## Decision at 3,000

Require **both** of these at the same checkpoint. Show the same checks at 500
as a preliminary result. All comparisons use unrounded counts and errors.

* **Retention.** Each loss against the original forecast must stay strictly
  below ten percentage points. Use vm482's 14,336 A glyphs at +7 and 2,048
  solid Discs centers within two pixels at +8. Same open recordings 1001,
  3001, 3002 and 3003, one frozen vm241 Transformer at 960k, 24 observed
  frames. Keep the closed exam sealed. Also report true-future reconstruction,
  held frames, per-recording counts, paired changes and alternate center checks.
* **Acquisition.** On the 1,224 clean vm437 held-out cursor clips require
  exact object layouts on all four frames in at least 95% of clips and at
  least 75% of the standard-rate improvement on **each** of board-edge MAE
  and occupied-tile MAE. Divide the reduction from original by the 1×
  reduction at that same update count. These continuous checks still have
  range when object and command accuracy saturate. Report command readback,
  false lights and layout groups too. Exact recovery uses sharp templates,
  so an initial miss can reflect blur even when object locations are legible.

A pass is evidence for coexistence at that budget on this schedule only.
A protected forecast with weak reconstruction indicates limited adoption.
A sharper board alongside falling forecasts indicates continued interference.
Compare relative progress across rates without claiming an equal-quality
match from unequal cursor scores. The cursor test uses static clips and
does not measure playing skill. Verify pixels and decisions independently,
include a video and offline viewer with matched examples, and document
negative results.
