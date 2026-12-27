# 00480 · Does subtracting mean lamp brightness preserve both command mappings?

**Complete · 2026-12-26.** Source `exp/vm-00480` · [Plan](../tasks/00495-centered-lamps.md) · [Reproduce](Makefile)

**Centering the five lamp inputs raised joint movement accuracy from zero to 99.81%.** The adapter learned the reversed controls by update 486 and kept the original command mapping throughout training. Both modes reproduced every route taken with the correct commands supplied. Navigation still solved only 45 of 288 original mazes and 34 reversed mazes.

[Compare centered and uncentered forecasts](/home/user/data/research/visual-motor-agent/exp_00480/comparison.html) · [Watch the switch](/home/user/data/research/visual-motor-agent/exp_00480/videos/forecast.mp4) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00480/summary.json)

![Matching commands on equally bright boards before and after centering](images/accuracy.png)
## One change from vm479

In A, Up and Down are bright. In B, Left and Right are bright. The attempted command is a separate input. A uses the usual controls and B exchanges the horizontal commands. Two lamps are at 225 and three at 48 in either pattern. The encoder still sees exactly these pixels. The adapter receives each lamp's mean intensity divided by 255, now minus the average over all five lamps on that same board. There is no further scaling.

| Adapter input | Up | Down | Left | Right | Click |
| --- | ---: | ---: | ---: | ---: | ---: |
| Centered A | +0.4165 | +0.4165 | −0.2776 | −0.2776 | −0.2776 |
| Centered B | −0.2776 | −0.2776 | +0.4165 | +0.4165 | −0.2776 |

Each lamp scales a learned 4 × 4 matrix. We add all five contributions to an identity matrix. The 80 weights start at zero. During training the entire row for an attempted command enters the frozen predictor. When acting, the highest score selects one direction. Only the predicted movement uses this translation. The simulator always receives the attempted command.

We held the [vm476](../00476-moving-target/README.md) vision, movement and route networks fixed. We used [vm479](../00479-equal-lamps/README.md)'s 1,024 B training layouts, seed 49201, 192 roots and four successive latent predictions per update. The adapter learned from 2,000 AdamW updates with cosine decay from 0.001. It saw no original A examples, replay, mapping labels or route targets. The correct-mapping reference ran separately before training. Its visual codes, movement forecasts, plans and played routes matched vm479 byte for byte. We evaluated the 288 open starts and kept the closed exam sealed.

## Movement prediction

A conflict is a state and attempted direction for which A and B produce different outcomes. The last column requires the correct cursor, goal and wall layout under both cues for the same conflict. Each count is out of 14,032.

| Mapping | A correct | B correct | Both correct |
| --- | ---: | ---: | ---: |
| Correct commands supplied | 14,022 | 14,015 | 14,005 |
| Uncentered, 2,000 updates (vm479) | 0 | 14,015 | 0 |
| Centered, before training | 14,022 | 0 | 0 |
| Centered, 100 updates | 14,022 | 0 | 0 |
| Centered, 500 updates | 14,022 | 14,015 | 14,005 |
| Centered, 2,000 updates | 14,022 | 14,015 | 14,005 |

Joint accuracy reached 99.81% against a 95% target. A reached 99.93% and B reached 99.88%, both above 99%. The learned command maps were correct. The frozen predictor also missed the same 27 pairs when given the correct commands. Across all 31,848 moves the centered model got 31,831 right in A and 31,829 in B at the end. Up and Down stayed at 15,917 and 15,922 correct out of 15,924 in A and B respectively at every measured snapshot.

The A command map never changed. In B, Right began sending Left at update 479. For seven updates the two horizontal buttons both sent Left. At 486, Left began sending Right. The B mapping stayed correct through 2,000. The uncentered adapter completed the reversal earlier at 335 but applied it in both modes.

## Why did the original mapping survive?

| Lamp pattern | Attempt | Final score for Left | Final score for Right |
| --- | --- | ---: | ---: |
| A | Left | 1.563 | −0.699 |
| A | Right | −0.719 | 1.544 |
| B | Left | 0.156 | 1.049 |
| B | Right | 1.079 | 0.184 |

The scores are unrestricted numbers. Consider a Left press. Before training the score for sending Left was 1 and the score for Right was 0. Training on B raised the Right score to 1.049 in B while pushing it down to −0.699 in A.

There is a simple reason for the ratio. On every B example the Left and Right lamps have identical values, so their two learned matrices receive identical updates. The same holds for the other three lamps. We checked that weights within each group were identical at all 2,001 saved states. Because the five centered inputs sum to zero up to rounding, only the difference between the two groups' weights matters. The two B-bright positions contribute a total input of +0.833 in B and −0.555 in A.

As a result, each change from the identity score in A equals **−⅔ of the change in B**. The largest discrepancy across every saved score was below 0.00000016. These particular disjoint patterns and the identity initialization favor keeping the original mapping. The experiment tests one learned reversal and one default mapping. It leaves open whether two separately learned rules survive sequential training.

## Navigation

The four-step planner considered all 256 direction sequences, executed the first button, received the actual board and planned again. A supplied rule clicked on visible overlap within the 32-decision budget. A stall is one blocked movement.

| Adapter input | Mode | Solved / 288 | Shortest | Timeouts | Stalls | Decisions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Raw (vm479) | A | 0 | 0 | 288 | 8,276 | 9,216 |
| Centered | A | 45 | 45 | 243 | 4,461 | 8,394 |
| Raw (vm479) | B | 34 | 33 | 254 | 5,108 | 8,602 |
| Centered | B | 34 | 33 | 254 | 5,108 | 8,602 |

The centered adapter matched the supplied-mapping reference exactly on plans, scores, actions and trajectories in both modes. That restored the 45 A solves lost in vm479. The planner's remaining errors persist even with the correct commands. Centering leaves the lit image and its effects on visual encoding and route estimates unchanged.

## Reproduction

Run `make test run OUT=/tmp/vm480-copy` in this directory with vm451, vm465, vm469, vm476 and vm479 available. The Makefile runs the reference checks in a separate process to keep planner precision settings out of training. [Training and evaluation](../dev/navcenter.py) · [Independent CPU verifier](../dev/navcenter_verify.py) · [Settings](/home/user/data/research/visual-motor-agent/exp_00480/config.json) · [All weights and scores](/home/user/data/research/visual-motor-agent/exp_00480/training.npz) · [Reference scores](/home/user/data/research/visual-motor-agent/exp_00480/baseline/summary.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00480/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00480/tag-verification.log) passed 132 tests, the media tests and independent CPU checks. It reproduced the experiment, scores, viewer, chart and video byte for byte.

## Next

Test retention of a learned mapping. Start from this adapter after it has learned the horizontal reversal in B. Then teach a vertical reversal in A without B replay. Check both command maps and paired board outcomes at each checkpoint. A positive result would require preserving a rule the adapter learned while adding a second rule.
