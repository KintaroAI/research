# vm-00284 · Read the middle of an expected display

**Complete · 2026-12-22.** Source `exp/vm-00284` · [Plan](../tasks/00299-midpoint.md) · [Model](../dev/midpoint_model.py) · [Scoring](../dev/midpoint_scores.py) · [Verification](../dev/midpoint_check.py) · [Makefile](Makefile)

**The Combined method got all 13,349 conflicting cells right at +7 on the familiar seven-frame schedule. Both timing corrections failed the transfer criterion.** At five frames per display, combining the two corrections reduced joint accuracy to 26.16%. The prediction time and the length of the hold matter.

[Watch the timing comparison](/home/user/data/research/visual-motor-agent/exp_00284/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00284/images/accuracy.png) · [Full scores](/home/user/data/research/visual-motor-agent/exp_00284/summary.json)

![Accuracy across the three display durations and continuous switching](images/accuracy.png)

## The intervention

Use both frozen predictors from [vm-00279](../00279-suffix/README.md). For each 24-frame history of the 128 paired boards, choose the one that best predicts the last eight observed frames from the preceding 16. Keep that choice the same for all four methods.

- **Raw** reads each of the eight predicted images at its own time.
- **Alignment** is the unsuccessful [vm-00283](../00283-alignment/README.md) correction. After observing two complete equal intervals of at least four frames between image changes, extend the current image to at least four appearances by predicting up to three repeats. Shift the 24-frame input by that many steps and count the repeats towards the forecast horizon.
- **Middle** takes Raw's eight simultaneous outputs. Infer the interval by the same test. Reuse the last observation for the rest of the current display. For each subsequent display, use the predicted image closest to its midpoint, clipping to the available outputs. If we cannot infer an interval, leave the forecast alone.
- **Combined** uses Middle on Alignment's shifted input. For a new seven-frame display, it infers three additional copies. The center of the *next* display is ten steps ahead of the last observation, seven beyond the shifted input. Its predicted image serves as the estimate for +7 and +8. No future frames or extra waiting are required.

Each method uses the same two distinct frozen checkpoints. The experiment changes how time is represented around each prediction. It cannot establish a reduction in forgetting during learning.

## Open histories

Each row averages over all possible ages at one duration on the same 128 boards. Mean is glyph accuracy over A and D and all eight horizons. Joint at +7 requires the corresponding cell to be right in both histories when their answers differ. Age zero is the first observed frame of a board.

| Frames | Method | A +7 % | D +7 % | Joint +7 | Joint % | Mean % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 7 | Raw | 88.09 | 88.14 | 11,524 / 13,349 | 86.33 | 85.86 |
| 7 | Alignment | 86.14 | 85.94 | 11,458 / 13,349 | 85.83 | 86.05 |
| 7 | Middle | 93.05 | 96.64 | 12,241 / 13,349 | 91.70 | 96.94 |
| 7 | Combined | 100.00 | 100.00 | **13,349 / 13,349** | **100.00** | **98.23** |
| 5 | Raw | 43.55 | 44.93 | 3,868 / 9,531 | 40.58 | 63.18 |
| 5 | Alignment | 48.68 | 60.00 | 4,645 / 9,531 | 48.74 | 66.21 |
| 5 | Middle | 43.69 | 44.93 | 3,883 / 9,531 | 40.74 | 70.70 |
| 5 | Combined | 26.04 | 60.00 | 2,493 / 9,531 | 26.16 | 68.67 |
| 9 | Raw | 85.09 | 86.89 | 13,332 / 13,349 | 99.87 | 58.94 |
| 9 | Alignment | 77.75 | 77.78 | 13,344 / 13,349 | 99.96 | 52.03 |
| 9 | Middle | 98.07 | 96.83 | 12,599 / 13,349 | 94.38 | 84.70 |
| 9 | Combined | 96.21 | 93.78 | 11,881 / 13,349 | 89.00 | 83.84 |

At seven frames per display the +7 target is exactly one change ahead at every age. At age zero Middle improved joint hits from 89 to 801 of 1,907. Combined got all 1,907. The detector was inactive on all 1,024 Discs histories. Every method kept 1,142 food hits and 1,265 poison hits out of 2,048 each at +8.

**A faster clock needs a second change.** At five frames, ages zero through two require one change and contain 5,721 conflicts. Ages three and four require two and contain another 3,810. All four methods got zero joint hits on those 3,810. Combined also lost ground at the single change, from Raw's 3,868 hits to 2,493. Every history had enough evidence for the clock and every suffix choice selected the intended specialist.

**A slower clock changes the denominator.** At nine frames the first two ages require no change at +7, so they contribute no conflicts. This helps explain why Raw can score 99.87% joint and still average only 58.94% over all horizons. Ages five through eight lack two complete visible intervals, so both corrections fall back to Raw there. The suffix comparison assigned 41 of the 1,152 A histories to the D predictor. All 41 were at age one, which contributes no conflicts at +7. Large average gains for both midpoint methods came with more than one point lost on joint conflicts. Neither met the transfer test.

## A continuous stream with switches

We used rapid short-burst draw 1 from [vm-00282](../00282-crossing/README.md) after developing the previous timing test on draw 0. We started from four boards, issued forecasts at seven-frame intervals separately for each age, and let the last +7 pixel winner predict next. The first choice uses the observed suffix. Informed uses the upcoming action.

| Method | Age-zero misses | Total misses | Informed misses |
| --- | ---: | ---: | ---: |
| Raw | 27,590 | 52,125 | 28,439 |
| Alignment | 32,116 | 56,622 | 32,084 |
| Middle | 14,083 | 38,567 | 14,360 |
| Combined | 4,080 | 28,560 | 0 |

Each method faces 229,376 letters. Combined missed exactly 4,080 at each age, all preventable given the true next rule. The informed result measures whether the selected specialist can produce its own rule's answer. A working system still needs to pick a specialist without knowing the future.

**Decision.** Both midpoint methods passed the familiar-cadence test. Keep Combined as an upper reference on this regular task. The same open boards helped develop the readout. Exact equality of consecutive images, a constant period and the availability of both specialists are strong assumptions.

## Verification

Raw and Alignment on the seven-frame displays and Discs matched the archived controls. We checked every transported letter, the forecasts and trajectories of the continuous boards, all scores and decisions, and reran inference on 64 histories per input file. No closed exam inputs were used.

Run from this directory using the project CPU environment and the vm-00222, vm-00250, vm-00282 and vm-00283 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00284` passed 72 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Use the observed change sequence to put the inputs on the model's familiar seven-frame clock. Predict one change at a time. For targets two changes away, feed the first prediction back and compare with holding the first estimate.
