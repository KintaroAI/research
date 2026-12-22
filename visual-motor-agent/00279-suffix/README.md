# vm-00279 · Can the input history select its own predictor?

**Complete · 2026-12-21.** Source `exp/vm-00279` · [Plan](../tasks/00294-suffix.md) · [Model](../dev/suffix_model.py) · [Scoring](../dev/suffix_scores.py) · [Checks](../dev/suffix_check.py) · [Makefile](Makefile)

**Both histories end on the same board. Their earlier frames were enough to pick the right specialist in all 1,792 letter cases.** Two frozen predictors reached 86.32% joint correctness. The unresolved error is concentrated at the instant the board changes.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00279/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00279/images/accuracy.png) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00279/summary.json)

![Results for the two fixed choices, shuffled assignment, prediction error and informed assignment](images/accuracy.png)

## Recognizing a rule before making a prediction

We used the initial and final Reduced checkpoints from [vm-00250](../00250-third-rule/README.md). Original learned spatial shifts (A) and moving Discs. Later had an additional 96k ticks of letter substitution (D). Each predictor has 2,699,200 parameters. They share a frozen encoder and decoder.

1. Give each predictor the first 16 of the 24 observed frames. Ask it to predict observed frames 17 through 24.
2. Compare its prediction to those eight frames. Add the mean squared errors in latent space and in unrounded pixel space. Choose the lower sum, with ties to Original.
3. Forecast eight unseen frames with that predictor using all 24 observed frames.

This costs two short predictions and one full prediction. For verification we also ran the other full prediction. The short pass uses four of the usual six input clips, with their positions aligned to the right. That removes eight frames of context from the comparison. We have no measurement of how a longer history would affect it. Each decision starts fresh with no world label, strip, age, stored route or feedback from the future.

## Open histories

| Choice | A +7 % | D +7 % | Joint +7 % | Food +8 % | Poison +8 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 88.09 | 6.80 | 0.20 | 55.91 | 61.62 |
| Later | 6.54 | 88.13 | 0.55 | 49.90 | 55.57 |
| Shuffled | 47.94 | 48.18 | 22.69 | 55.81 | 61.57 |
| Lower error | 88.09 | 88.13 | **86.32** | 55.81 | 61.67 |
| Informed | 88.09 | 88.13 | 86.32 | 55.91 | 61.62 |

Joint requires correct answers on both versions of each of the 13,349 cells where the rules disagree. The 128 held-out boards recur at seven ages. Shuffled preserves choice counts within each age, pooling the two rules, and separately permutes the Discs choices. Informed sends D to Later and everything else to Original. The error rule matched all informed letter choices. It picked Original on 1,012 of 1,024 Discs histories. There is no unique right choice on Discs. Food lost two hits out of 2,048 and poison gained one versus Original.

**Advance to learning.** Joint beat the strongest uninformed control by 63.63 percentage points and cleared the 60% joint, 80% D and 45% food checks. This is recognition with two existing specialists on familiar tasks. It leaves open how to create and maintain them during one life.

## Why the joint score is still below 90%

At the first frame of a new board, age zero, only 88 of 1,907 conflicts were correct on both rules at +7. Across ages one through six it was 11,435 of 11,442. That puts 1,819 of the 1,826 joint errors at age zero. Of the individual misses on those conflict cells at that age, A repeated the current letter 1,040 times out of 1,582 and D did so 962 times out of 1,585. The correct board at +8 is the same here. Joint rose to 801 of 1,907 at that horizon. This suggests a timing problem. It does not explain all the errors or establish that the underlying rule was learned for arbitrary boards and periods.

## Verification

The encoder saw the prefix and the withheld part separately, zeroing the other pixels each time. Concatenating their codes reproduced the entire history exactly. Fixing the batch shape avoided convolution rounding differences in an initial check. Only the first four codes entered the short predictor. The full eight-frame forecasts matched the archived forecasts byte for byte for both models on all three worlds. A second GPU pass checked the evidence and deployed frames. An independent CPU reading with literal shorter inputs agreed on all 2,816 choices, found no ties and confirmed the scores. We used the open recordings only.

Use the project CPU environment, the GPU environment on an RTX 3090 and the vm-00222 and vm-00250 archives. From this directory run

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00279` passed 83 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Start two identical writable copies of the A and Discs predictor. Let the same observed errors assign every episode to one of them. Compare with one model and a pair that split training independently of the input. Measure forgetting on long returns to all three tasks and check each copy separately when the automatic choice fails.
