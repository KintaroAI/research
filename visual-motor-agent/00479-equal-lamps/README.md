# 00479 · Can the adapter distinguish equally bright control patterns?

**Complete · 2026-12-26.** Source `exp/vm-00479` · [Plan](../tasks/00494-equal-lamps.md) · [Reproduce](Makefile)

**The adapter sent the same commands under both equally bright lamp patterns.** After 2,000 updates on reversed controls it applied the reversed rule in both modes. Joint accuracy on conflicting commands fell from 99.88% in vm478 to zero. Supplying the correct mapping directly gave 99.81% on the very same boards. All 2,000 training losses and the entire weight trajectory matched vm478 exactly.

[Compare the two patterns](/home/user/data/research/visual-motor-agent/exp_00479/comparison.html) · [Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00479/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00479/summary.json)

![Matched lamps, real outcomes and model predictions](images/accuracy.png)

## What changed?

Only the original cue changed from [vm478](../00478-command-adapter/README.md). Before, all five A lamps were dim. Here both patterns light two squares. Lamp intensities summed to 594 across the five 8 × 8 patches when taking the mean of each patch. We checked identical whole-image brightness on every matched state.

| Mode | Up | Down | Left | Right | Click | Horizontal controls |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | 225 | 225 | 48 | 48 | 48 | Original |
| B | 48 | 48 | 225 | 225 | 48 | Reversed |

These pairs indicate the controls in effect. A separate command specifies the move. The adapter sees five mean intensities divided by 255. It adds a learned linear function of these values to a 4 × 4 identity matrix. Each row translates one attempted command into scores for four directions. The frozen vision model also sees the lit board.

We first measured reconstruction, movement and planning when we supplied the correct command mapping on each pattern. We then repeated vm478 from zero residual weights. The same 1,024 training layouts, seed 49201, 192 roots per update, four chained predictions and 2,000 AdamW updates trained only the adapter on B. No original examples, replay, mode labels or route targets during adaptation. The original vm476 vision, movement and route networks stayed frozen. Training used continuous rows and the same latent loss as vm478. Deployment selected the highest score. We checked every loss and weight against vm478, along with the B predictions and routes. Only the 288 open mazes were tested. The closed exam stayed sealed.

## The two patterns always produced the same command

Both cues passed each button through unchanged until update 329. At 329, Right began sending Left in both modes. For six updates both horizontal buttons sent Left. At 335, Left began sending Right. Both modes then kept the reversed mapping through update 2,000. Up and Down stayed unchanged. Across all 2,001 saved matrices per mode, the largest difference between corresponding A and B scores was below 0.00000036.

| Attempt | A score for Left | A score for Right | B score for Left | B score for Right |
| --- | ---: | ---: | ---: | ---: |
| Left | 0.08247 | 1.07295 | 0.08247 | 1.07295 |
| Right | 1.08063 | 0.12846 | 1.08063 | 0.12846 |

These are final scores before taking the largest entry. This confirms the brightness shortcut suggested by vm478. Every lamp received almost the same learned weights. Moving the two bright patches changed the scores too little to change any command. The adapter had only one training pattern, so this measures transfer to a different cue. The run leaves open how it would learn after seeing both cues.

## One-move prediction

We counted exact cursor, target and wall layouts on 14,032 state-command pairs where the two rules have different outcomes. The last column requires a correct answer under both rules for the same pair. The supplied row sends the intended motor direction directly to the frozen model. The vm478 row is the previous comparison with a dim A cue.

| Mapping or checkpoint | A correct | B correct | Both correct |
| --- | ---: | ---: | ---: |
| Correct mapping supplied | 14,022 | 14,015 | 14,005 |
| Identity at start | 14,022 | 0 | 0 |
| 100 updates | 14,022 | 0 | 0 |
| 500 updates | 0 | 14,015 | 0 |
| 2,000 updates | 0 | 14,015 | 0 |
| vm478 at 2,000 | 14,032 | 14,015 | 14,015 |

The original rule failed the 99% per-mode threshold and the paired score missed 95%. On 14,022 A conflicts the model predicted the B outcome. Ten matched neither. With the correct command supplied the same network reached 99.81% paired accuracy. Both patterns reconstructed all 7,962 input boards accurately using the decoder's fourth frame. The frozen movement skill remained accessible with the appropriate command.

Over all 31,848 movements, A fell from 31,831 correct to 17,809. Vertical commands stayed at 15,917/15,924. B rose from 17,814 to 31,829 with 15,922 vertical commands correct throughout the four snapshots.

## Navigation

The four-step planner compared 256 paths, took one action, received the real outcome and planned again. Click was supplied on visible overlap within 32 decisions. A stall counts one blocked movement. The adapter only remapped commands inside the movement model. The world always executed the attempted button under its real rule.

| Mapping | Mode | Solved / 288 | Shortest | Timeouts | Stalls | Decisions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Correct supplied | A | 45 | 45 | 243 | 4,461 | 8,394 |
| Learned | A | 0 | 0 | 288 | 8,276 | 9,216 |
| Correct supplied | B | 34 | 33 | 254 | 5,108 | 8,602 |
| Learned | B | 34 | 33 | 254 | 5,108 | 8,602 |

The new A cue itself affected navigation. With the intended command mapping, solves fell from 93 on the previous dim boards to 45 here, and the route estimator's mean absolute error rose from 1.122 to 1.337 moves. That happened before fitting the adapter. With the learned mapping, A lost the remaining 45 solves. All 288 failures revisited a position and 268 involved a blocked move. B kept the same 34 solves as vm478. One seed and one new cue cannot tell us how well this generalizes.

## Reproduction

Run `make test run OUT=/tmp/vm479-copy` here with vm451, vm465, vm469, vm476 and vm478. The Makefile separates the supplied-mapping reference from training so that the planner's IEEE float32 setting stays local to planning. [Code](../dev/navequal.py) · [CPU verifier](../dev/navequal_verify.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00479/config.json) · [References](/home/user/data/research/visual-motor-agent/exp_00479/baseline/summary.json) · [All command scores and weights](/home/user/data/research/visual-motor-agent/exp_00479/training.npz) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00479/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00479/tag-verification.log) passed 123 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Subtract the mean of the five lamp intensities from each intensity before it enters the adapter. Keep the images, training stream and frozen networks identical. Test whether the relative pattern is enough to retain the original mapping while learning the reversal from B alone. This would leave the visual effect of the lit board in place.
