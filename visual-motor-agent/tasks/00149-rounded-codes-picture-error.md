# Task 00149: The Picture Error for a Rounded Code (experiment vm-00136)

**Date:** 2026-11-29
**Status:** Complete (2026-11-29), pending tag `exp/vm-00136` (the owner's word of 2026-11-29: "yes please"): two runs of one life differ by more than the differences looked for (the food held at tick 8 by up to .08), so the rounding and the picture error cannot be said to add; across both runs the picture error helps the poison and stops the fading of a rounded code's dream, and the picked code brings back a part of the next frame and of the pace; with 2 levels the picture error harms; the court's ball is untouched. Two independent reviews found the weight set on the wrong frames and that a rounded disc code's dream of a stretch differs with the device and the batch. One seed, four disc lives run twice.

## Context

vm-00135 (task 00148) left one cell of a two-by-two empty. The predictor of vm-00134 learnt from two errors: its next code against the eye's code of the real next frame, and the frame the hand paints from its next code against the real next frame. The rounded codes of vm-00135 learnt from the first alone, since a pick of levels passes no gradient. The control showed that each of the two things holds the disc world's dream on its own:

| The food held at dreamed tick 8 (the exam) | Code error alone | Code error and picture error |
|---|---|---|
| Code not rounded | .186 (QD0) | .271 (AD16) |
| Code rounded to 8 / 2 levels | .268 / .291 (QD8, QD2) | not run |

I proposed to fill the cell; asked what I meant, I explained it, and the owner: "yes please".

## The change (`dev/latent_wm.py`, `--soft W` with `--levels`; 0: as vm-00135)

- **The picture error of the expected code.** For every number the predictor gives the chances of its levels. The expected next code is each number's levels weighed by those chances (chances .7 for level .43 and .3 for level .71 give .51). The hand paints that code, and the picture is held against the real next frame. The error's gradient goes to the predictor only, with the weight W beside the cross-entropy; the eye and the hand take none of it. The dream is unchanged: every number takes its most probable level.
- **`--pick 1` (mine):** the hand paints the picked code instead (every number's most probable level, the code the dream will use and a code the hand knows), and the gradient is passed to the chances as if the expected code had been painted (straight through the pick).

**The weight.** In vm-00134 the two errors had the weight 1 each, and both were squared errors. Here the first is a cross-entropy, so 1 means nothing by itself. Before the lives I measure, on the 60,000-tick weights, the size of each error's gradient on the predictor: for AD16 the picture error's against the code error's, for QD8 and QD2 the picture error's against the cross-entropy's. W is set so that the picture error weighs against the cross-entropy as it weighed against the code error in vm-00134 (rounded to one figure).

**The weight as measured** (2026-11-29, before any life; `exp_00136/scratch/weigh136.py`, on the exam's frames with the weights at 10,000, 30,000 and 60,000 ticks). In vm-00134's AD16 the picture error's gradient on the predictor is .45, .20 and .31 of the code error's (AB16: .28, .28, .16). With the weight 1 the picture error of a rounded code's expected code would be .0048, .0032 and .0035 of the cross-entropy's for QD8, .0149, .0081 and .0070 for QD2 and .0137, .0067 and .0054 for QB8: on the exam's frames two to three hundred times smaller than the cross-entropy's in the disc world with 8 levels, some eighty times too little for vm-00134's balance. The weights that give vm-00134's balance, the mean over the three ticks rounded to one figure: **80** for the disc world with 8 levels (the picked code the same), **30** with 2 levels, **30** for the court with 8 levels.

## What is run

Seed 1, 60,000 ticks, 16 tokens a frame, everything else as vm-00135.

| Arm | World | Levels | The picture error | Its weight |
|---|---|---|---|---|
| XD8 | the discs | 8 | of the expected code (what was agreed) | 80 |
| XD2 | the discs | 2 | of the expected code (mine: do bits gain too?) | 30 |
| XD8h | the discs | 8 | of the picked code, straight through (mine: the other way to bring it back) | 80 |
| XB8 | the court | 8 | of the expected code (mine: a guard, the court's gain must stay) | 30 |

**Beside them, from their files:** vm-00135's QD8, QD2, QB8 (rounded, the code error alone) and QD0, vm-00134's AD16 and AB16, vm-00120's OD and OB.

## How it is seen

As vm-00135: `wm_measures.py` through `latent_wm.Latent`, the dream with `mode`: the exam's working set (the regular part, the course, 32 long dreams), the life's own world on 64 starts. The life's log: the cross-entropy, the picture error, the two shares (`miss`, `move`).

## Readings, set before the results

One seed an arm: a look. Two runs of one seed differ by up to .06 of the food held at tick 8 and .025 of next-frame skill (vm-00122).

1. Are the discs held longer with both than with either: the food at tick 8 above .27 to .29, the poison above .32 to .40?
2. Does the next frame come back toward the unrounded code's (.529 on new discs; rounded .446 and .400)?
3. The pace (the poison's way by tick 8: rounded .714 and .678, AD16 .812) and the fading (the bright pixels at tick 32: 634 and 665 of the world's 695).
4. Does the long dream stay a clean world?
5. The court: is anything lost (the ball held for 18 ticks, valid frames .820)?

**What I expect** (written before any life ran): a part of the gain, not the sum.

- **XD8:** next-frame skill on new discs comes half of the way back (about .48); the food held at tick 8 in about .30 of the dreams (a gain at the edge of what two runs differ by); the pace a little better (the poison's way by tick 8 about .75).
- **XD8h** holds the discs at least as often as XD8, since its picture is painted from the code the dream will use, and gains less at the next frame.
- **XD2** gains less than XD8: the expected value of a bit is a coarse thing.
- **XB8:** nothing lost in the court.
- I am not sure the two add at all: the rounding may already do what the picture error did for the unrounded code (keep the dream on codes the hand can paint).

## The same lives run again (added 2026-11-29, after the lives were scored and reviewed; mine)

A second review, of the report against its files, pointed out that the yardstick I use for "what two runs of one seed differ by" is the token model's (vm-00122), that no life on codes was ever run twice, and that two arms here differ in their eye and hand as well as in what was changed (lives on a card do not repeat bit for bit). So four of the disc lives are run again with their own seed and settings, to have this model's own yardstick:

| Arm | The life run again |
|---|---|
| YQD8 | vm-00135's QD8 (8 levels, the code error alone) |
| YXD8 | XD8 (8 levels, the picture error of the expected code) |
| YXD8h | XD8h (the picked code) |
| YAD16 | vm-00134's AD16 (not rounded, both errors) |

**What I expect** (written before any of them ran): two runs of one life differ by about what the token model's did (.06 of the food held at tick 8, .025 of next-frame skill), and by some tens of bright pixels at tick 32. If XD8's two runs differ in bright pixels by as much as XD8 differs from QD8 (58), the claim that the picture error mends the fading falls; I expect it to stand for the expected code and not to be decidable for the picked one.

## Results (2026-11-29)

Four lives of 60k ticks (seed 1) and, after the reviews, four disc lives run again; beside them vm-00135's QD8, QD2, QB8 and QD0, vm-00134's AD16 and AB16, vm-00120's OD and OB. The README has the tables and the pictures.

- **1. Are the discs held longer with both than with either?** Not that I can tell: the food is held at tick 8 in .268 and .348 of the dreams with the rounding alone, .271 and .320 with the picture error alone, .301 and .367 with both (the expected code) and .293 and .314 (the picked code), where two runs of one life differ by up to .080. On the exam the poison gains from the picture error in every run (the poison at tick 8 in .324 and .311 with the rounding alone and in .359 and .402, .395 and .385 and .396 and .387 with the picture error (the expected code, the picked code, the code not rounded); the nearest two runs are closer than two runs of one life differ by, and on the lives' own discs nothing of it shows), and the rounding adds nothing to it.
- **2. The next frame.** next-frame skill .529 and .541 unrounded, .446 and .457 with the rounding alone, .487 and .473 with the picked code, .466 and .466 with the expected code: the rounding's cost is firm, and the picked code brings back a part of it in both runs. With 2 levels it falls (.363 against .400).
- **3. The pace and the fading.** The poison's way by tick 8: .812 and .799, .714 and .696, .756 and .739 and .710 and .725 in the same order. The stuff: with the expected code 692 and 741 bright pixels at dreamed tick 32 against 634 and 671 with the rounding alone and 575 and 594 unrounded (the world 695); with the picked code 657 and 709, not decided: with the expected code the dream fades less in both runs (on the exam not at all within 32 ticks, and in the second run the count ends above the world's).
- **4. The long dream** keeps more of its stuff with the expected code (641 and 695 bright pixels at tick 200 in its two runs, 659 on the other card, against 554 and 567 and 498); the picked code's 604 and 676 is not clearly more.
- **5. The court:** nothing lost in the ball (held for 18 ticks against 18); valid frames at tick 32 fewer (.789 against .859); one run each.
- **The lives run again:** two runs of one life differ by up to .080 of the food held at tick 8 on the exam (.094 on own discs), .043 of the poison, .014 of next-frame skill, .018 of the poison's way and 52 bright pixels at tick 32. I had expected the token model's differences: right at the next frame, too small for the food. As I had it, the claim about the fading stands for the expected code and is not decided for the picked one.
- **My expectations:** right that nothing like the sum is there, for the court, for XD8h against XD8 in what is held; not decidable by this model's own yardstick for XD8's food; wrong for XD8's next frame (a sixth of the way back, not half), for the pace with the expected code (no better), for XD8h at the next frame (it gains more than XD8, not less) and for XD2 (it loses).
- **Found by two independent reviews** (of the code, and of the report against its files; each top finding checked by a second reviewer):
  - nothing wrong in what learns from what (the eye is not taught by the predictor; the picture error moves the predictor alone);
  - **the weight was set on the wrong frames:** `weigh136.py` measured the gradients on the exam's worlds. On the lives' own batches (`weigh136_own.py`) the picture error's share of the predictor's gradient was .66 (XD8), .69 (XD8h), .53 (XD2) and .31 (XB8) against .44 in AD16 and .44 in AB16; the rule on own batches gives 56, 26 and 41;
  - **a rounded disc code's dream of one stretch is one of many** (`devices136.py`): by dreamed tick 8 the dream of a stretch made alone, on the other card or on the CPU differs visibly from the one made on the RTX 4090 in a batch in .938, .875 and .875 of 16 stretches (QD8); with the card the exam's shares held move by up to .03, its valid frames by up to .05;
  - **the yardstick was borrowed** (the token model's): hence the lives run again;
  - **summing-up sentences that said more than the numbers** in this report and in vm-00135's (the picked code "the better form", the fading "surely mended", "the reach is set by something else", "held as often" for the poison): rewritten; every number had matched the files but four approximate wordings;
  - small things mended: options that would do nothing are refused; `score --name` for any set; `strip`'s labels and the token model's tick; a summary scored since says `cuda` or `cpu`; vm-00135's count of served balls (columns one too low, one of the world's serves counted twice).

## Verification

- With `--soft 0` a rounded life's three losses are what they were (a checkpoint of vm-00135 under the old code and the new).
- The expected code is the levels weighed by the chances; the picked code's picture error has the expected code's gradient path.
- The picture error reaches the predictor and neither the eye nor the hand; the eye's and the hand's step is the painting error's alone.
- A short life with each option runs and keeps its files.
- The whole dev suite.
- Done: `tests/test_latent_wm.py` (22), the whole dev suite 2,270 passed, 34 skipped; 113 checks on the eight lives' files, the lives run again and the counts made after them (`exp_00136/scratch/vm136_check.py`), none failed; four checkpoints of vm-00134 and vm-00135 dream the same frames and give the same three losses under the new code as under the old; one of the code while the lives ran (three reviewers with different lenses: what learns from what, the dream and its scoring, the scratch counts; each top finding checked by a second), and two of this report and vm-00135's against their files, before and after the lives were run again (four reviewers and then three; about 1,240 and then some 1,300 numbers recomputed; in the first round four approximate wordings were off, in the second none). The code review found nothing wrong in what learns from what, and found the dreams that differ with the device (section 6), the weight measured on the wrong frames (Method), a count of served balls one column off in vm-00135, and options that did nothing without saying so. The reviews of the reports found summing-up sentences that said more than the numbers, in both rounds, and that the run-to-run yardstick was the token model's (section 7). All of it is mended in the code, in this report and in vm-00135's; the last round's corrections were not checked again by a reviewer.
