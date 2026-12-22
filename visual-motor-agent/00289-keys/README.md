# vm-00289 · Choosing one predictor from visual activity

**Complete · 2026-12-22.** Source `exp/vm-00289` · [Plan](../tasks/00304-keys.md) · [Selector](../dev/keys_model.py) · [Scores](../dev/keys_scores.py) · [Checks](../dev/keys_check.py) · [Makefile](Makefile)

**A small selector matched 2,809 of the 2,816 decisions of three competing Transformers after seeing just 24 examples.** The choice needs only the shared encoder and the saved channel correlations. Joint letter accuracy fell by 0.57 percentage points. The same seven disagreements persisted with more examples.

[Watch the disagreements](/home/user/data/research/visual-motor-agent/exp_00289/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00289/images/accuracy.png) · [All counts](/home/user/data/research/visual-motor-agent/exp_00289/summary.json)

![Routing comparisons, example forecasts and agreement with the three-model selector](images/accuracy.png)

## Learning a routing key

The three [vm-00281](../00281-third-copy/README.md) predictors eventually separated after learning D again. Freeze this favorable 816k checkpoint and the shared vm-00222 vision. Draw 112 new 24-frame histories each of A, D and Discs. A shifts the board by one position, D substitutes each letter in place. The new letter grids exclude the prior training and test boards under both transformations. The new motion examples come from training seed 2. Shuffle these 336 examples once.

For each example ask all three predictors which can best predict observed frames 17–24 from frames 1–16. This is the **Suffix** teacher. No task labels enter calibration. It chose copy one on every A example, copy two on every Discs example and copy three on every D example. After 24 examples the three copies had received 13, 7 and 4 examples respectively.

The shared encoder produces six clips with 64 channels at each of 16 locations. Subtract each channel's mean across all locations and clips of the current history. Build one 64 × 64 matrix per input using each method.

- **Lag** sums the products between each channel now and every channel one clip later at the same location.
- **Static** sums the products at the same time and location. Every encoded clip still contains four ordered frames.
- **Scrambled** uses Lag after independently shuffling the six clips within each example, including at test time.

Normalize the matrix to unit length and add it to the running sum for the teacher's choice. At test time choose the sum most similar to the current matrix by cosine. No Transformer comparison or stored episodes are needed for this lookup.

## Open forecasts

Every method selects from the same frozen candidate images. Joint at +7 counts both answers correct on 13,349 conflicts between A and D. Food and poison are +8 detections across four open Discs recordings. All figures are percentages. The last four columns use 336 calibration examples.

| Method | Joint at 24 | Joint at 96 | Joint at 336 | A | D | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suffix reference | 86.75 | 86.75 | 86.75 | 89.45 | 87.93 | 59.23 | 67.87 |
| Lag | 86.18 | 86.18 | 86.18 | 88.90 | 87.93 | 59.23 | 67.87 |
| Static | 81.93 | 84.11 | 83.71 | 87.97 | 86.48 | 59.23 | 67.87 |
| Scrambled | 51.40 | 49.80 | 49.77 | 62.65 | 75.96 | 58.30 | 66.60 |

**Lag passed the usefulness test.** At 336 it scored above 60% joint, 80% D and 45% food and lost less than two points on each compared with Suffix. The seven disagreements were one A board (Board 38, zero-based index 37) across all seven ages. Routing that board to D cost 80 individual A hits and 76 joint hits. Lag agreed with Suffix on 889/896 A, 896/896 D and 1,024/1,024 Discs histories. Static agreed on 877, 882 and 1,024 respectively. Scrambled agreed on 599, 763 and 1,000, sending 24 motion cases to letter copies.

**The stronger order test failed.** Lag beat Scrambled by 36.41 joint points but Static by only 2.47. The plan required at least ten points against both. Scrambling alone is a weak control because it adds randomness to each lookup.

## Cost and limits

Each selector stores three sums of 4,096 double precision numbers, 96 KiB total. Lag needs 80 outer products of 64 channels per input and three cosine comparisons. It could call one full predictor after encoding, saving three short Transformer forecasts and their decodes per query after calibration. Calibration itself cost 1,008 short forecasts across the full 336 examples, or 72 at the first reading. We scored stored predictions from all copies, so the experiment measures accuracy and call counts. It provides no wall-clock speed estimate.

The selector exploits specialists that have already learned their skills. This is one mixed calibration draw on pure histories, with the same original test boards and recordings. It leaves the problem of allocating updates when the predictors are still identical.

## Verification

The independent CPU check reconstructed all 336 teaching decisions, every saved sum, 25,344 test choices and the scored counts. It also replayed 64 histories per world from the frozen weights. Those sampled choices matched the parent GPU choices despite small numerical differences in cost. The closed exam stayed unopened.

From this directory with the project CPU environment and the vm-00222 and vm-00281 archives, run the following.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00289` passed 85 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Start with empty sums. Allow an input that matches none of the occupied sums to claim an unused copy. Test this without a teacher across visit orders before assigning actual gradients.
