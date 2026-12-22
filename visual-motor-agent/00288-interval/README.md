# vm-00288 · Recognizing the clock from one interval

**Complete · 2026-12-22.** Source `exp/vm-00288` · [Plan](../tasks/00303-interval.md) · [Model](../dev/interval_model.py) · [Scores](../dev/interval_scores.py) · [Checks](../dev/interval_check.py) · [Makefile](Makefile)

**One complete interval was enough for perfect glyph reads on all four regular schedules.** When short and long displays alternated, the estimate always pointed to the wrong duration. Accuracy then fell to 53.125%, below the unmodified 64.96%.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00288/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00288/images/accuracy.png) · [All counts](/home/user/data/research/visual-motor-agent/exp_00288/summary.json)

![Forecasts at fixed and alternating intervals, followed by accuracy across six schedules](images/accuracy.png)

## What the predictors see

We froze both [vm-00279 predictors](../00279-suffix/README.md) and their shared vision. We generated 64 new letter boards disjoint from the training and open boards under combinations of both rules. A shifts all 16 letters in reading order. D substitutes a different letter at each position using a fixed cycle. Each rule runs continuously within its history. The current board and all display durations are matched across rules. Each query supplies 24 visible frames, with no rule, clock or phase label.

- **Raw** chooses the predictor that best forecasts the last eight observed images from the first 16, then uses its eight forecasts from the entire history.
- **Two** follows [vm-00286](../00286-events/README.md) if it sees two complete equal intervals of at least four frames. Otherwise it uses Raw.
- **One** trusts the latest complete interval of at least four frames. When only three distinct boards are visible it uses the oldest twice to fill the first two positions.

When triggered, both methods display the last four boards for 6, 7, 7 and 4 frames, replaying the familiar clock for predictor selection and forecasting. They keep the current image until the estimated next change, then use the chosen model's +7 image. If a second change is due, the same model sees its own predicted image as the newest board and predicts again. When a display has already outlasted the estimated duration, both methods treat the current frame as the last of the display. No future observations enter a forecast.

## All eight horizons and the +7 conflict test

Mean is the percentage of correct glyphs across both rules, 16 positions and all eight forecast horizons. Joint requires both predictions correct where A and D disagree at +7. Histories count pairs of A and D inputs. Each row tests every age of the current display.

| Duration | Histories | Raw mean | Two mean | One mean | Raw joint | Two joint | One joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 256 | 30.90 | 100 | 100 | 1.58 | 100 | 100 |
| 6 | 384 | 62.74 | 100 | 100 | 63.51 | 100 | 100 |
| 8 | 512 | 72.57 | 95.90 | 100 | 99.56 | 100 | 100 |
| 10 | 640 | 58.10 | 76.72 | 100 | 100 | 100 | 100 |
| Alternating | 4,096 | 64.96 | 64.96 | 53.125 | 83.44 | 83.44 | 46.16 |
| Jitter | 3,572 | 68.21 | 68.62 | 71.46 | 78.04 | 73.99 | 67.94 |

One gained 23.28 points in mean at duration ten without losing anything on the other regular schedules, passing the regular criterion. Two fell back to Raw in 448 of the 640 ten-frame histories and 64 of the 512 eight-frame histories. One filled the missing fourth board in all these cases. At duration ten, ages zero through two have the same target under both rules at +7. Errors at these ages disappear from the conflict test. Raw scored 100% joint while missing 68,656 glyphs across eight horizons.

## When timing fails

Each stress test uses eight blocks per board. Alternating repeats six and ten in turn. Jitter draws each duration independently from five, seven and nine. These counts include repeated inputs and give longer current displays more weight because every age is tested.

One triggered on every history and always chose the intended specialist under both rules. On Alternating it got the change count wrong on 15,360 of 32,768 forecast times. On Jitter it misestimated the current duration on 2,452 of 3,572 histories and the change count on 8,156 of 28,576 forecast times. **Every glyph error of One occurred when it predicted the wrong number of changes.** At the correct change count even the second imagined board read perfectly. On Jitter the mean improved but joint fell by 10.11 points against Raw.

Two never triggered on Alternating and triggered 1,113 times on Jitter. Neither detector fired on the 1,024 open Discs histories. We rescored the unchanged vm-00286 fallback at +8, with 1,142 food and 1,265 poison hits out of 2,048 each.

**Reject One as a general replacement.** The loss on Alternating exceeded the two-point limit. The inputs have exact repeats, familiar transformations and a known training cadence. A correct nearest-glyph read allows pixel errors. This is an inference result with two pre-existing skills and no learning.

## Verification

An independent physical timeline checked every input and deadline. We replayed both translated histories for each board and rule, checked every triggered choice and glyph forecast, checked Raw on 64 histories per schedule and rule, and compared Two to the parent on supported inputs. The closed exam stayed unopened.

From this directory with the project CPU environment and the archives of vm-00222, vm-00250 and vm-00286, run the following.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00288` passed 96 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Use a short history of completed intervals to learn which duration follows which. Compare to always repeating the last duration and to the most frequent single duration. Keep the regular and irregular scores separate.
