# vm-00286 · Predict a change, then feed it back

**Complete · 2026-12-22.** Source `exp/vm-00286` · [Plan](../tasks/00301-events.md) · [Model](../dev/events_model.py) · [Scoring](../dev/events_scores.py) · [Verification](../dev/events_check.py) · [Makefile](Makefile)

**The predictors got all 3,810 two-change conflicts right on the fast display.** With the same inputs and no second prediction they got zero. Across all eight future frames, the new method read every letter correctly at the five- and seven-frame cadences. At nine frames per display it reached 85.89%. All remaining letter errors on those regular displays occurred where the method lacked enough history to measure the interval twice.

[Watch two changes](/home/user/data/research/visual-motor-agent/exp_00286/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00286/images/accuracy.png) · [Scores and model usage](/home/user/data/research/visual-motor-agent/exp_00286/summary.json)

![Timing normalization and feedback across three display lengths](images/accuracy.png)

## What the system sees

Use the same two distinct frozen predictors as [vm-00279](../00279-suffix/README.md). Only the surrounding timing code changes. We developed this test after [vm-00284](../00284-midpoint/README.md) failed when two changes fell within one forecast. Its boards, clocks and switching draw are reused here. The two new durations were absent during training but familiar from that test. A correct letter means the glyph reader matched the target. The rendered pixels can still differ.

1. Look for three changes in the 24 observed images. The last two complete intervals must match, with each at least four frames long. Otherwise use the original predictions and original model choice.
2. Take the four successive images and display them to the predictors for 6, 7, 7 and 4 frames. This recreates the known training cadence and ends four frames into the current display. Select a predictor by its error on the already observed final eight frames of this representation.
3. Read the selected model's +7 image as the first change. Use the observed clock to put this image at the expected time. Before that time repeat the last observed image.
4. If a second change is due, drop the oldest image, append the model's own rounded first prediction, and ask the same predictor again. It sees the same 6, 7, 7, 4 timing. No new observation, text label or target is supplied.

**Hold** omits step four. **Events** uses all four. **OriginalChoice** keeps the original, unadjusted suffix comparison when selecting the predictor. This is inference with no training or replay. It assumes a known training cadence and depends on exact repeated pixels.

## Open boards

Each duration uses all possible ages on 128 boards. Mean is glyph accuracy over both rules and all eight horizons. Joint at +7 requires two correct answers to the paired histories when their correct letters differ. Raw and Combined are the unmodified and best familiar-cadence methods from vm-00284.

| Frames | Method | Mean % | Joint +7 hits | Joint +7 % |
| ---: | --- | ---: | ---: | ---: |
| 5 | Raw | 63.18 | 3,868 / 9,531 | 40.58 |
| 5 | Combined | 68.67 | 2,493 / 9,531 | 26.16 |
| 5 | Hold | 85.00 | 5,721 / 9,531 | 60.03 |
| 5 | Events | **100.00** | **9,531 / 9,531** | **100.00** |
| 5 | OriginalChoice | 100.00 | 9,531 / 9,531 | 100.00 |
| 7 | Raw | 85.86 | 11,524 / 13,349 | 86.33 |
| 7 | Combined | 98.23 | 13,349 / 13,349 | 100.00 |
| 7 | Hold | 98.21 | 13,349 / 13,349 | 100.00 |
| 7 | Events | **100.00** | **13,349 / 13,349** | **100.00** |
| 7 | OriginalChoice | 100.00 | 13,349 / 13,349 | 100.00 |
| 9 | Raw | 58.94 | 13,332 / 13,349 | 99.87 |
| 9 | Combined | 83.84 | 11,881 / 13,349 | 89.00 |
| 9 | Hold | 85.89 | 13,349 / 13,349 | 100.00 |
| 9 | Events | **85.89** | **13,349 / 13,349** | **100.00** |
| 9 | OriginalChoice | 85.68 | 13,349 / 13,349 | 100.00 |

On the five-frame clock, a +7 forecast needs one change at ages zero through two and two changes at ages three and four. Hold got all 5,721 single-change conflicts right and none of the 3,810 two-change conflicts. The second prediction recovered every one of the latter. At seven frames only one change is needed for +7, but two are needed for +8 at age six. The second prediction also recovered the 4,096 letters missed by Hold across those eight horizons.

At nine frames, age zero and age one have no conflicts at +7 because the current board remains correct. At ages five through eight only one complete interval is visible. The fallback to Raw in those cases accounts for all 41,613 errors out of 294,912 letters over the eight horizons. Normalizing the selector's input changed 41 choices on A at age one, saving 608 letters compared with OriginalChoice. Across all three regular clocks Events chose the original checkpoint for all 2,688 A histories and the later checkpoint for all 2,688 D histories.

## Motion and real switches

The detector never activated on the 1,024 moving Discs histories. All methods picked the original predictor 1,012 times and retained 1,142 food hits (55.76%) and 1,265 poison hits (61.77%) at +8.

On the four continuous boards, rapid short draw 1, the previous +7 winner chooses the next predictor. Each of the three methods missed 28,560 of 229,376 letters across the seven ages, matching Combined. Raw missed 52,125. All three routed 7,420 forecasts to the original model and 6,916 to the later one. Supplying the actual upcoming rule gave zero errors. Predicting another change within the eight-frame forecast helped the faster regular clock. The unannounced rule changes still cost accuracy.

**Advance the representation on regular displays.** The gains over Raw exceed five points on both changed clocks, the joint and food checks pass and two-change performance clears 75%. These are four small repeating orbits in the switching test, with familiar actions and perfect holds. The method has no fallback for a clock that is confidently inferred but then changes. Its dependence on the original training rate, two pre-existing specialists and lossless repetition limits what this demonstrates about general prediction. No retention under learning was measured.

## Verification

We independently reconstructed both model candidates on all regular letter histories. This included two successive predictions from each of 128 normalized inputs per rule and predictor, with the second seeing the rendered first forecast. Every +7 candidate image and every decoded letter across eight horizons matched. The audit checked the continuous routes and compared their predictions and fallback images to the vm-00284 archive, then recounted the measures. No closed exam data were used.

From this directory use the CPU environment and the vm-00222, vm-00250, vm-00282 and vm-00284 archives.

```sh
export OUT="$(mktemp -d)"
make test run
```

A clean export of `exp/vm-00286` passed 73 tests. All result files, the chart and the video reproduced byte for byte.

## Next

Use fresh boards and new display durations. Test whether accepting one complete interval can help on long holds without overreacting to uneven timing. Compare to two confirmed intervals and include a stream that changes speed.
