# vm-00267 · Can a spare branch learn the reverse rule?

**Complete · 2026-12-21.** Source `exp/vm-00267` · [Plan](../tasks/00282-reserve.md) · [Earlier study](../00266-loop/README.md) · [Makefile](Makefile)

**The old skills stayed intact. The new branch learned very little.** All 4,864 old test windows kept their original scored pixels. Both ways of choosing the new branch selected the right histories after recruitment. At 24,000 new examples only 167 of 12,288 paired cells passed both rules (1.36%). The best checkpoint reached 2.53% at 12k. None passed the planned 95% threshold.

**The new context changed how well the frozen memory kept cue order.** A linear classifier could read the new answer from the state immediately after the cues on 99.70% of held-out paired cells. After the distractors, a classifier fitted for that point reached 23.56%. The gap suggests intervening earlier in memory formation. Swapping cue order still changed the measured state in every paired cell.

[Watch the predictions](/home/user/data/research/visual-motor-agent/exp_00267/videos/forecast.mp4) · [Chart](/home/user/data/research/visual-motor-agent/exp_00267/images/accuracy.png) · [Exact counts](/home/user/data/research/visual-motor-agent/exp_00267/summary.json) · [Memory probes](/home/user/data/research/visual-motor-agent/exp_00267/probe.json) · [Selector](/home/user/data/research/visual-motor-agent/exp_00267/selector.json)

![Both selectors, all training checkpoints and results by delay](images/accuracy.png)

## What changed

We started from the calibrated seed 1 Budget model in [vm-00266](../00266-loop/README.md), before its switch to N. That model saw a visible e marker followed by two letter grids. At each cell the second letter is one step forward or backward around a, b, c, d. After 12 to 64 distracting frames, the model must produce m for forward and n for backward. This is familiar rule R. Novel rule N opens with f and reverses the answers. Each page lasts four frames. Test histories are matched across rules except for that opening marker. Each pair of histories also swaps the cue order while keeping its distractors identical.

The original predictor uses a frozen Transformer looking at the final 24 frames, a recurrent state of 32 values per spatial position and two of four correction branches. Branches 0 and 3 were idle in the last 1,024 calibration updates. We took the first of those, branch 0, with its two earlier Adam updates intact. For N it supplies the entire correction to the Transformer's forecast. It gets the usual forecast, last code, clock and normalized final recurrent state. The opening marker can select a branch but has no separate input to its readout.

We trained only that branch's 25,792 parameters. The vision model, Transformer, final shared projection, GRU, gate, three other branches and their optimizer states stayed frozen. The new branch saw the same 24,000 N-only windows in the same order as the earlier shared continuation. We used 6,000 Adam updates of four windows at 0.0002 without weight decay or old examples. Training minimized the sum of code and pixel mean squared errors across all eight forecast frames. These are supervised windows with known episode boundaries. The closed exam stayed unopened.

## Coexistence and retention

Before is the source checkpoint. Shared is the earlier Budget model after adapting its shared memory, gate, active branches and final projection on N. Marker and Learned evaluate **the same protected training run** with two selection rules. The original and shared controls reproduced the earlier forecasts byte for byte. Values are percentages.

| Model | R | N | Both | A | D | Joint A/D | Order | Food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 100.00 | 0.00 | 0.00 | 88.56 | 88.27 | 86.10 | 99.56 | 47.07 |
| Shared, 24k | 0.00 | 100.00 | 0.00 | 88.23 | 87.63 | 85.44 | 2.47 | 39.26 |
| Marker, 24k | 100.00 | 1.36 | 1.36 | 88.56 | 88.27 | 86.10 | 99.56 | 47.07 |
| Learned, 24k | 100.00 | 1.36 | 1.36 | 88.56 | 88.27 | 86.10 | 99.56 | 47.07 |

R and N require both cue orders correct at +7 on the same cell. Both requires all four answers across the two markers and two orders. There are 128 pairs of 16 cells at each of six delays. A shifts letters and D substitutes letters in place. Each covers 14,336 cells. Joint A/D requires both correct on 13,349 conflicting cells. Order is earlier first-page recall on 4,096 paired cells. Food is the Discs center within two pixels at +8 on 2,048 targets. We checked the unchanged forecasts directly, including both A/D horizons, at every checkpoint.

| N windows | Marker N hits | Marker Both % | Learned Both % | Learned Both at 48 frames % | At 64 frames % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| 500 | 53 | 0.43 | 0.43 | 0.00 | 0.05 |
| 3,000 | 199 | 1.62 | 1.62 | 0.20 | 0.20 |
| 6,000 | 161 | 1.31 | 1.31 | 0.44 | 0.39 |
| 12,000 | 311 | 2.53 | 2.53 | 0.88 | 0.54 |
| 24,000 | 167 | 1.36 | 1.36 | 0.29 | 0.00 |

Both untrained delays also missed the 90% requirement. At 24k the branch got 12,358 of 24,576 individual N letters right (50.28%). It gave the same answer in 12,017 of 12,288 paired cells. Only 167 pairs were correct, 94 were reversed and 10 fell outside those categories. Single-letter accuracy hides this collapse.

## Could the model choose the right branch?

**Marker** checks the opening four frames against the known all-f image. **Learned** begins with the old path. After the first four futures arrive it compares the old model's error on that batch with the mean loss over the final 1,024 mixed calibration steps. The ratio was 18.78, above the preset fourfold trigger. The selector searches all observed clips for the code with the smallest worst-case distance to its nearest match in each of the four histories. It discovered the first clip in all four. The largest matching RMS distance was 0.000097. The nearest runner-up was 0.38034. We used one quarter of the latter as the acceptance radius, 0.09509. A single 16 × 64 code persists as the visual key.

Before recruitment Learned sends every history through the old path. Afterward it matches the key anywhere in the observed clips. All 23,996 subsequent training histories matched. On the open recordings, it selected all 1,536 N histories and none of the 4,864 old histories. Removing the first clip from the search removed all N detections. From 500 windows onward, the two selectors gave identical scored forecasts on the entire open set.

The learned policy was checked against the actual training assignments. We trained on every new window and did not run a separate adaptive stream. The selector was given one recruitment opportunity at the actual switch. A conspicuous constant marker makes this a favorable setting. We have no estimate of false recruitment during an ordinary life, and we did not test unknown boundaries or changing visual markers.

## Where did the order signal weaken?

With only N training data, we fitted two diagnostic linear classifiers to the frozen normalized state at each location. One reads immediately after the second cue. The other reads after all distractors. Each shares coefficients across positions and delays, with ridge penalty 1 on the summed squared error and an unpenalized intercept. These probes predict binary answers directly. They bypass image generation, have access to the measurement time, and never change the model. Their paired scores measure how accessible the answer is through a linear readout.

| Distractor frames | N after cues % | N after gap % | Final N distance | Final R distance | Branch hits of 2,048 | Branch N % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 99.71 | 29.93 | 0.077 | 2.560 | 67 | 3.27 |
| 16 | 99.66 | 32.18 | 0.050 | 2.712 | 66 | 3.22 |
| 24 | 99.71 | 27.25 | 0.027 | 2.790 | 17 | 0.83 |
| 32 | 99.76 | 22.61 | 0.020 | 2.796 | 11 | 0.54 |
| 48 | 99.66 | 17.14 | 0.019 | 2.792 | 6 | 0.29 |
| 64 | 99.71 | 12.26 | 0.017 | 2.780 | 0 | 0.00 |

The distance columns are mean Euclidean distances between raw 32-value states on opposite cue orders. On N this separation fell from 0.905 after the cues to 0.035 after the gap. With R it grew from 2.398 to 2.738. The two predictions share distractors, so an independent binary guess for each order is a poor baseline for these probe scores. Across all delays the classifiers passed 12,251 and 2,895 of 12,288 pairs respectively. This is evidence of weak final separation under the new marker. The low branch score may also involve the single branch's capacity, optimization or pixel loss. The experiment cannot isolate these factors or establish that order information is gone.

## Reproduction

[Features and inputs](../dev/reserve_cache.py) · [Model and selector](../dev/reserve_model.py) · [Training](../dev/reserve_train.py) · [Evaluation](../dev/reserve_eval.py) · [Scores](../dev/reserve_scores.py) · [Probes](../dev/reserve_probe.py) · [Audit](../dev/reserve_audit.py) · [Controls](../dev/reserve_checks.py) · [Media](../dev/reserve_media.py)

Use the project environments and the RTX 3090 with vm-00222, vm-00263 and vm-00266 in the data directory. Allow about 3.4 GiB for temporary features plus 0.4 GiB for the results. The video uses the first held-out pair at a 24-frame gap under both markers. From this directory run

```sh
export OUT="$(mktemp -d)"
export CACHE="$OUT/features"
make test run
```

A clean export of `exp/vm-00267` passed 17 tests. The cached inputs, every model and optimizer checkpoint, training traces, 14 forecast archives, scores, routing statistics, diagnostic probes, chart and video reproduced byte for byte. The CPU audit also passed.

## Next

Test whether the opening marker puts the GRU in the wrong starting state for preserving order. Keep the learned selector and isolated output branch. During training and evaluation on recognized N histories, replace only the state immediately after the marker with the familiar post-marker state, then process the actual cues and distractors normally. Check whether final separation, N and Both recover while all old forecasts remain fixed. This intervention would require one saved familiar state. Success would motivate a learned correction at that point.
