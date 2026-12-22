# vm-00273 · How long should a branch wait through a burst of misleading outcomes?

**Complete · 2026-12-21.** Source `exp/vm-00273` · [Plan](../tasks/00288-bursts.md) · [Previous experiment](../00272-confirm/README.md) · [Makefile](Makefile)

**Four consecutive wins rejected all 130 bursts.** Waiting for four reduced live letter errors from 5,554 to 706 compared with waiting for two. That is an 87.29% reduction across the two conflicting rules, including all genuine changes after the clean prefix.

**The clock matters.** Under Four, each of the 11 real changes after 6k took four feedback decisions to resolve, spanning 128–208 rendered frames. Four met the allowance of 100 completed examples. It missed a literal 100-frame deadline every time. Only immediate switching met that deadline on every change.

[Watch a double, a triple and a real change](/home/user/data/research/visual-motor-agent/exp_00273/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00273/images/accuracy.png) · [Live counts](/home/user/data/research/visual-motor-agent/exp_00273/visits.json) · [Held-out scores](/home/user/data/research/visual-motor-agent/exp_00273/summary.json)

![Switching costs for four confirmation rules, timing of each actual change and held-out accuracy](images/accuracy.png)

## Live performance after 6,000 clean examples

The controller has two possible explanations for an identical opening. We vary how many times in a row the other explanation must predict better before we use it next. The previous experiment's 325 isolated misleading outcomes now come in 65 bursts of two and 65 bursts of three. This interval contains 11 genuine changes and 32,508 R/N forecasts of 16 letters each.

| Wins required | False switches on doubles | On triples | Wrong forecasts per real change | Frames through switch | Within 100 frames | Letter errors / 520,128 | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65 | 65 | 1 | 32–52 | 11/11 | 5,378 | 98.966% |
| 2 | 65 | 65 | 2 | 64–104 | 8/11 | 5,554 | 98.932% |
| 3 | 0 | 65 | 3 | 96–156 | 1/11 | 3,650 | 99.298% |
| 4 | 0 | 0 | 4 | 128–208 | 0/11 | 706 | 99.864% |

A false switch leaves the correct path after feedback. A wrong forecast here uses the wrong path before seeing feedback. Mean switching times were 41.5, 82.9, 124.0 and 165.1 frames. All four policies recovered from every genuine change within 100 examples. Four alone met the planned combination of at least 90% fewer false switches than Two, fewer errors and recovery within 100 examples.

### Why waiting for two lost its advantage

Consider a burst of three. One switched away after the first misleading outcome, predicted incorrectly on the next two and missed the first clean example. Two missed the third misleading example and the next two clean ones. Three waited until the burst was over, then missed three clean examples. **All three lost the same 48 letters per triple.** Four kept its original choice throughout.

| Wins | Wrong examples per double | Per triple | Wrong examples after clean feedback resumes, double / triple | Wrong examples on all genuine changes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 3 | 1 / 1 | 11 |
| 2 | 2 | 3 | 2 / 2 | 22 |
| 3 | 0 | 3 | 0 / 3 | 33 |
| 4 | 0 | 0 | 0 / 0 | 44 |

For each false switch the wrong path lasted 64–104 frames on a double and 96–156 frames on a triple, counted from the first wrong selection through recovery. All other wrong selections came at genuine changes. S had no late letter errors. Each policy made two additional R/N letter errors on the correct path. Four saved 325 wrong forecasts following misleading evidence and paid for 22 extra wrong forecasts on real changes compared with Two. The net saving was 303 × 16 = 4,848 letters.

**Scoring the displayed answers would favor One.** Errors against the displayed feedback were 4,338, 8,674, 8,850 and 5,906 respectively. A false switch can temporarily match a corrupted answer. The scorer keeps the original rule as the primary measure.

## What changed during learning?

The number of false switches during the clean first 6,000 examples fell from 77 to 22, 8 and 4 as the wait grew. Including acquisition, R/N letter errors were 20,878, 20,983, 19,013 and 16,136 respectively.

All four runs assigned the same examples to training. At every checkpoint, model weights, optimizer moments, initial recurrent states and unfinished training queues matched. All four passed 104 reversed R examples to the N learner and omitted 221 reversed N examples. A reversed R answer is a valid N answer on this input. Disagreement with the source does not prove a harmful gradient. The longer wait protected the choice of predictor while leaving training equally exposed to the misleading outcomes.

## The comparison

[vm-00272](../00272-confirm/README.md) asked whether waiting for a second win rejects isolated misleading outcomes. Here the same **number** of outcomes is wrong, with new positions. We compare one, two, three and four consecutive wins. Three is the shortest streak that can outlast a double. Four can outlast a triple.

All four runs start from the same [vm-00266 Budget](../00266-loop/README.md) seed 1 calibration. The model watches 63,000 examples across 42 visits. Rules R and N share an opening page. Each cell's next letter depends on the order of two cues before a distraction. R answers m for forward and n for backward. N answers the opposite. S has a distinct opening and answers o or p. Familiar A, D and first-page recall O interrupt the stream. Discs is tested separately.

The controller remembers a prediction path for each recognized opening. It can choose the original frozen predictor or a learned branch on the same frozen Transformer and vision model. A branch trains a readout and a 512-value starting state for a frozen recurrent network. Recruitment and updates use groups of four examples, as in [vm-00271](../00271-hidden/README.md).

1. Commit the forecast using the current path.
2. Observe the eight outcome frames. When the current error exceeds four times the calibration mean, the other path can earn a win by having strictly smaller error. Error combines code and pixel mean squared errors.
3. Switch for the next encounter once the challenger has enough consecutive wins. A low error, tie, incumbent win or completed switch clears the count. Other openings leave it alone.
4. Assign training credit immediately, using the original single-comparison rule. Only the prediction choice waits. Both candidates are computed up to the next possible update, so these results say nothing about computational savings.

The first 6,000 examples were clean. Then we swapped every m and n in all eight target frames on 104 R and 221 N examples. R received 22 doubles and 20 triples. N received 43 doubles and 45 triples. Each burst had at least eight clean examples on either side within a stable visit. Inputs were unchanged. The learner saw no rule name, transition notice, correction or noise flag. We scored each forecast at the seventh future frame against the underlying answer.

**Time convention.** One example, or window, ends with one feedback decision. The training histories contain 6, 7, 9 or 11 clips of four rendered frames. Adding the eight target frames gives 32, 36, 44 or 52 frames per example. We sum the full examples through the decision that restores the correct path. The next forecast can use it immediately. These are concatenated episodes with variable durations. They do not form a continuous game running one controller step per frame.

## Frequent changes favor faster decisions

Each frozen checkpoint was tested with clean feedback and with 48 reversed examples arranged as 12 doubles and eight triples in separate blocks. The tests restart from the same saved state for that policy, including any wins in progress. The controller must still choose before receiving feedback.

Joint credit requires a correct letter in the same cell under both cue orders on all three rules. There are 12,288 joint cells. The individual error count covers 49,152 R/N letters. Both measures include every transition. The 48- and 64-frame columns refer to the unseen distraction lengths inside examples, distinct from the time to switch.

| Feedback at 63k | Wins | Joint % | At 48 frames | At 64 frames | Individual errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 1 | 96.875 | 96.875 | 96.875 | 768 |
| Clean | 2 | 96.875 | 96.875 | 96.875 | 1,536 |
| Clean | 3 | 93.750 | 93.750 | 93.750 | 2,304 |
| Clean | 4 | 93.750 | 93.750 | 93.750 | 3,072 |
| Bursts | 1 | 92.448 | 90.625 | 92.969 | 1,536 |
| Bursts | 2 | 92.448 | 90.625 | 93.750 | 2,304 |
| Bursts | 3 | 91.667 | 87.500 | 93.750 | 2,688 |
| Bursts | 4 | 93.750 | 93.750 | 93.750 | 3,072 |

**No policy reached the earlier 95% joint target with burst feedback.** Four had the highest joint accuracy but twice as many individual letter errors as One. Four concentrated all its errors in the first two pairs of each block. One lost fewer letters but spread mistakes across more pairs. At the unseen delays only Three missed the 90% target at 63k, at the 48-frame delay. Clean One and Two first passed both targets at 6k and stayed above them. All 3,328 familiar A/D/O/Discs test histories retained their scored pixels.

The final test contained 48 changes of the required R/N path, including the switch from the saved N choice to the first R block. It also contained 48 misleading examples. Here One missed 48 forecasts on changes and 48 from bursts. Four missed 192 on changes alone. One beat Four on individual errors here. Four beat One on the long live stream.

A useful rule of thumb for these particular data follows from counting missed forecasts. Four costs three extra forecasts per real change relative to One. It saves one per misleading example in the tested bursts. Four therefore beats One when there are **more than three misleading examples per real change** and both branches are accurate apart from the switches. The live ratio was 325/11, the held-out ratio 48/48. This accounting assumes full reversals, clean separation and immediate feedback. It does not predict behavior on arbitrary noise.

## Limits and verification

This is a one-seed pilot. Bursts perfectly impersonated the opposing rule for at most three consecutive outcomes. Positions were randomized inside stable visits, away from boundaries. We chose four wins knowing the maximum corruption length. The test cannot establish that four is optimal for unknown noise, longer bursts, changes overlapping corruption or other worlds. The paired cue orders need not give independent evidence.

We checked the original stream, the modified targets and each saved decision. One reproduced vm-00271 through the clean prefix. CPU checks reconstructed the training assignments and batch timing, verified saved optimizer states and recounted live and held-out scores from the rendered forecasts. The closed exam stayed unopened.

[Bursts](../dev/bursts_data.py) · [Control](../dev/confirm_model.py) · [Run](../dev/bursts_run.py) · [Training](../dev/confirm_train.py) · [Evaluation](../dev/confirm_eval.py) · [Live scoring](../dev/bursts_live.py) · [Held-out scoring](../dev/confirm_scores.py) · [Verification](../dev/bursts_checks.py) · [Audit](../dev/bursts_audit.py) · [Media](../dev/bursts_media.py)

Use the project Python environments, an RTX 3090 and the archived vm-00222, vm-00263, vm-00266 and vm-00271 outputs. Allow 9 GiB for temporary inputs and 3 GiB for results. From this directory run the following commands.

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00273` passed 54 tests. The cached inputs, every model and optimizer checkpoint, training traces, 72 forecast archives, scores, routing statistics, live forecasts, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Test whether a second visual signal can shorten the wait. Let a weak background cue correlate with the current rule without revealing it perfectly. Compare the same cue with its timing shuffled. Keep the burst count and example durations fixed. Measure how often the controller switches correctly within 100 rendered frames and what it pays in false switches when the cue is wrong.
