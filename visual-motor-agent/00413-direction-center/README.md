# vm-00413 · Can unlabeled centering recover the original direction classifier?

**Complete · 2026-12-24.** Source `exp/vm-00413` · [Plan](../tasks/00428-direction-center.md) · [Frozen classifier study](../00412-direction-probe/README.md) · [Original cursor runs](../00411-cursor-squares/README.md) · [Reproduction](Makefile)

**Centering helped the classifiers distinguish Left from Right. All four corrected classifiers missed every Up and Down case after 10,000 updates on Discs.** The best result was Lower LR. It got 144 of 150 horizontal directions right and 0 of 30 vertical directions. That is 80% of all boards but only 48% when each direction carries equal weight.

[Inspect the 180 starts](/home/user/data/research/visual-motor-agent/exp_00413/comparison.html) · [Watch the comparison](/home/user/data/research/visual-motor-agent/exp_00413/videos/forecast.mp4) · [Scores and confusion matrices](/home/user/data/research/visual-motor-agent/exp_00413/summary.json)

Try **start 2** at 10k away. All four original classifiers say Right. The same four classifiers with centering correctly say Left. Now try **start 11**, where the target is directly above the cursor. All four centered classifiers choose a horizontal move. All four readers trained again with direction labels correctly say Up.

## What changed?

We tested whether the same offset across all boards could explain the original reader's loss of accuracy. We left the Transformer, vision model and the original four-direction classifier frozen. At each check we measured how the mean activation of the last Transformer block had changed since cursor teaching. Before classifying a test board we subtracted that change from its activations.

The classifier is linear with a bias, so this amounts to adding four constants to the original scores, one per direction. Every board receives the same four constants for that model and checkpoint. The corrections required **no new direction labels**. The original classifier had already learned from 228 labeled boards during vm-00412.

- **Fixed** uses that original classifier unchanged.
- **Centered** applies the mean correction before using the same classifier.
- **Refit** is the prior supervised comparison, which used 228 labeled examples at each check.

All three read only the first move. Actual game outcomes come from the original model using its five command squares. The diagnostic classifiers never controlled the cursor, issued clicks or changed the original trajectories.

## Primary check after 10k Discs updates

Balanced accuracy averages the four percentages correct for Up, Down, Left and Right. A reader that never chooses either vertical direction can reach at most 50%. A single repeated direction gives 25%. The last two columns compare the original model's own first move and the number of first targets clicked within 12 actions.

| Update method | Fixed | Centered | Change in points | Refit | Native first move | Native clicks /180 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 25.0% | 42.7% | +17.7 | 85.0% | 29.3% | 2 |
| Lower LR | 31.7% | 48.0% | +16.3 | 92.0% | 67.0% | 37 |
| Random 10% | 25.0% | 44.7% | +19.7 | 80.0% | 46.0% | 40 |
| Random 30% | 25.0% | 45.7% | +20.7 | 85.3% | 39.3% | 4 |

The fixed classifiers got all 75 Right starts correct and missed every Left start. Centering recovered 56–71 of the Left starts at a cost of 2–8 Right starts. Each method improved by the planned ten points or more. None met the stronger criterion, which also required 80% balanced accuracy and a result within ten points of refitting or better. Centering closed only 27–36% of the gap between the fixed and refitted scores.

The next table counts individual boards. Gained and lost refer to corrections and new errors relative to Fixed. Closer counts moves reducing the Manhattan distance, even if they differ from the horizontal-first teacher. Every centered move that brought the cursor closer at this checkpoint also matched the teacher.

| Method | Up /15 | Down /15 | Left /75 | Right /75 | Correct /180 | Closer /180 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 56 | 72 | 128 | 128 | 56 | 3 |
| Lower LR | 0 | 0 | 71 | 73 | 144 | 144 | 71 | 6 |
| Random 10% | 0 | 0 | 67 | 67 | 134 | 134 | 67 | 8 |
| Random 30% | 0 | 0 | 69 | 68 | 137 | 137 | 69 | 7 |

![First-move comparisons for the four methods with and without a mean correction](images/accuracy.png)

## What happens earlier and later?

Entries are **fixed → centered → refitted** balanced accuracy in percent. The taught checkpoint is the end of 100k cursor demonstrations. Away counts updates on Discs and then Breakout.

| Updates away | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| Taught | 100 → 100 → 100 | 98.3 → 98.3 → 98.3 | 97.7 → 97.7 → 97.7 | 96.7 → 96.7 → 96.7 |
| 32 | 42 → 64.7 → 98 | 94.3 → 94.7 → 96.3 | 90.3 → 88.7 → 92.3 | 81.3 → 82.3 → 95.7 |
| 500 | 26.7 → 49.7 → 94 | 79 → 62.3 → 89.3 | 38.3 → 54 → 80.7 | 25 → 46.7 → 90 |
| 10k | 25 → 42.7 → 85 | 31.7 → 48 → 92 | 25 → 44.7 → 80 | 25 → 45.7 → 85.3 |
| 200k | 25 → 21 → 43 | 25 → 26.3 → 48.3 | 25 → 31.3 → 52 | 25 → 26.7 → 46.3 |

Centering sometimes hurt. After 500 Discs updates, Lower LR lost 12 net vertical hits while gaining ten net horizontal hits. Its overall count fell by only two, yet balanced accuracy dropped 16.7 points. After 100k Discs and 100k Breakout updates, every centered reader again chose only Left or Right. None gained ten points and Ordinary fell below its fixed score.

## Why did vertical moves disappear?

Two observations help explain this result. These are descriptive checks of the saved scores after the planned comparison.

1. The calibration boards strongly favor horizontal moves. We took every ordered pair of different cells outside the two prior classifier splits. Only **36/852** had both objects in the same column, compared with 30/180 in testing and 114/228 in the original labeled fit. On these calibration boards, Ordinary's original mean scores were about 0.023, 0.021, 0.478 and 0.479 in Up, Down, Left, Right order. Centering restores those means. Both means used identical boards, so a change in the board mix between checkpoints cannot explain this effect.
2. The original classifier's scores varied much less across boards after training on Discs. For Ordinary the standard deviation of the Up score across the 180 test boards fell from 0.265 to 0.011, and Left fell from 0.486 to 0.016. At 10k, even the largest centered vertical score across all four methods was below 0.10. On every board the larger horizontal score exceeded 0.44. These linear scores can fall outside the range of probabilities. A constant shift cannot restore variation across boards.

The supervised readers could still classify 23–27 of the 30 vertical starts per method at 10k. This suggests useful vertical information remained accessible in the same features. The experiment cannot separate how much the calibration mix, reduced variation or changes in the direction of the features contributed. It also cannot establish that restoring the first move would restore play.

## Procedure and checks

- One existing training sequence per method from vm-00411. The two random methods selected a fresh fraction of weights for updates each tick. All weights contributed at inference. We compared five saved checkpoints per method. No new training, training replay or closed exam.
- [Capture](../dev/recenter.py) enumerated the 1,260 ordered pairs of different cells on the six-by-six board, removed all 408 pairs used in vm-00412 and generated fresh unmarked images of the remaining 852. Of these, 444 layouts had appeared in the original Transformer teaching stream. No demonstration frames or actions were used for calibration. Each input repeats one image for 24 frames. Calibration assumes access to the cursor world and this full board distribution. We did not test online estimation from a short play session.
- [Correction](../dev/recenter_correct.py) averaged 768 values in float64 over calibration boards, using the four top-row tokens of the first forecast grid after block six. The current mean was subtracted and the taught mean added. No held-out features entered either mean. All calibrations finished before the scoring code read test labels. The taught correction was zero for each reader. The ten-point and 80% thresholds used exact integer counts.
- [Independent reconstruction](../dev/recenter_verify.py) matched all 17,040 calibration vectors byte for byte. [Independent scoring](../dev/recenter_check.py) used the difference in projected scores to verify the four offsets, all decisions, gains, losses and thresholds. The [viewer](../dev/recenter_media.py) includes the score changes on individual boards.
- To inspect the score variation, take the population standard deviation down each column of `scores` in `center/Ordinary_100000.npz` and `center/Ordinary_110000.npz`. To obtain calibration score means, apply the taught `weights_L6` affine map from vm-00412 to the saved taught `mean`. Its last row is the intercept.

Run from this folder with the project's CPU and GPU environments, an RTX 3090 and the vm-00222, vm-00411 and vm-00412 archives. Set `DATA` to the parent of those archives if needed.

```bash
export OUT="$(mktemp -d)"
make test run EVAL_CARD=0
```

A clean export of `exp/vm-00413` matched the source manifest and passed 70 tests. We checked the reproduction commands. Starting from the frozen vm-00411 weights and vm-00412 diagnostics, the export reproduced every activation file, calibration shift, prediction, score, chart, viewer and video byte for byte. It did not repeat vm-00411 training.

## Next

Keep the same boards and frozen classifier. After centering, rescale each of the four scores to match its own spread at the end of teaching. Estimate all four scales from the unlabeled calibration boards. Compare against centering alone, with vertical hits and new horizontal errors reported separately. This tests whether correcting the loss of variation helps recover four directions. Rescaling could amplify noise.
