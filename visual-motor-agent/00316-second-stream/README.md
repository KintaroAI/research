# vm-00316 · Does the pause work on a second recording?

**Complete · 2026-12-22.** Source `exp/vm-00316` · [Plan](../tasks/00331-second-stream.md) · [Pause rule](../dev/steady_train.py) · [Training](../dev/second_stream_train.py) · [Verification](../dev/second_stream_check.py) · [Makefile](Makefile) · [Overnight findings](OVERNIGHT.md)

**Yes, on both recordings.** Waiting for 32 consecutive choices of the same writer before resuming updates raised D accuracy on this recording from 69.27% to 87.58% at 48k. It also delayed learning. At 12k the paused learner still trailed by 7.73 points on D. Both recordings started on A and were already known to us.

[Watch the writer decisions and predictions](/home/user/data/research/visual-motor-agent/exp_00316/videos/forecast.mp4) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00316/summary.json)

![Which windows were skipped and how both learners performed](images/accuracy.png)

## Paired comparison

The [first recording](../00315-steady/README.md) used seed 324. Here we took [a second recording](../00306-unbroken/README.md), seed 321, used earlier to develop the [Provisional router](../00308-probation/README.md). It changes the letters, motion, initial phases and switching times. It uses the same sequence format. Each 2,500-tick letter stream alternates between A (shift) and D (substitute) in stable and rapid stretches, then 500 ticks show moving Discs. Each board lasts seven ticks. No one tells the learner when the world changes.

Both runs started anew from the [vm-00241](../00241-discs/README.md) checkpoint at 960k, which already knew A and Discs. We kept vm-00222 vision and the 2,683,392 shared Transformer weights fixed. Each of three slots starts with 15,808 private values, its own AdamW moments and clock. AdamW uses 0.00030. We used a 3090 for this pair and a 4090 for the first pair. Compare treatments within each recording.

The router proposes a writer for each completed example of 24 input frames and eight observed targets. It uses a visual key and the frozen starting predictor's error. The first slot opens immediately. A spare can receive proposals at once but gets its first committed visual center only on its 32nd consecutive request. Both arms used identical recorded proposals and visual lookup decisions. The routing trace can be computed from observed frames alone and does not depend on the changing private weights.

* **All** trains once at every tick from 38 through 48,000.
* **Steady** skips that update if any of the previous 31 proposals differed from the current one. It checks only the available history at startup. A skipped update leaves parameters, optimizer state and clocks unchanged. Routing continues and there is no replay.

## Which writes changed?

There were 174 world changes and 258 changes of writer. The policies first differed at tick 533. Steady resumed at 564. Hidden labels were used to evaluate the choices.

| Policy | Single-world updates by slot | Mixed updates by slot | Total | Wrong slot on single-world writes |
| --- | ---: | ---: | ---: | ---: |
| All | 17,583 / 17,487 / 7,499 | 2,001 / 3,254 / 139 | 47,963 | 34 |
| Steady | 16,669 / 17,381 / 6,987 | 71 / 491 / 0 | 41,599 | 0 |

Steady discarded 4,832 of 5,394 mixed windows and 1,532 single-world windows, including all 34 mistakes. Those mistakes would have sent 29 A and five Discs updates to D. The 562 mixed updates it kept went to the previous world's slot before the router switched. Of those, 284 crossed D→A, 207 D→Discs and 71 A→D.

## Results on the second recording

The primary reader picked the nearest committed visual center from 24 visible frames. At tick zero it defaulted to slot one because there were no centers. At +7, joint counts both A and D right at the 13,349 positions with different answers. D counts all 14,336 letters. Food measures hits within two pixels at +8 for 2,048 targets in 1,024 Discs forecasts. All scores are percentages.

| Tick | All joint | Steady joint | All D | Steady D | All food | Steady food |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.20 | 0.20 | 6.80 | 6.80 | 55.91 | 55.91 |
| 500 | 0.10 | 0.10 | 6.79 | 6.79 | 55.81 | 55.81 |
| 3,000 | 15.80 | 6.75 | 19.36 | 10.57 | 57.13 | 56.54 |
| 6,000 | 36.02 | 25.40 | 39.41 | 28.27 | 56.05 | 55.66 |
| 12,000 | 72.45 | 64.82 | 75.59 | 67.86 | 57.76 | 57.52 |
| 24,000 | 64.59 | 83.70 | 66.71 | 86.19 | 59.18 | 58.69 |
| 36,000 | 63.59 | 85.17 | 66.00 | 87.61 | 58.15 | 58.06 |
| 48,000 | 67.58 | 85.12 | 69.27 | 87.58 | 57.96 | 58.69 |

Steady first passed all three floors (60% joint, 80% D, 45% food) at 24k, one reading later than on the first recording. All never reached 80% D. A fell to 75.70% for Steady and 73.56% for All at 3k. At 48k Steady had 87.98% A and 64.84% poison, compared with 88.02% and 64.79% for All. On all three late checks both the primary reader and the prediction-error alternative selected slot two on every D history in both arms.

## Did the improvement repeat?

Each mean uses the checks at 24k, 36k and 48k. Differences use unrounded scores.

| Recording | Mean D, All → Steady | Gain | Mean joint, All → Steady | Gain | Passes, All → Steady |
| --- | ---: | ---: | ---: | ---: | ---: |
| 324, [first pair](../00315-steady/README.md) | 77.90 → 87.45 | +9.55 | 75.95 → 85.02 | +9.07 | 0/3 → 3/3 |
| 321, this pair | 67.32 → 87.13 | +19.80 | 65.25 → 84.67 | +19.41 | 0/3 → 3/3 |

Both cleared the two-point D criterion and held all three floors. Matched random skips were tested only on the first recording. There, Steady beat that control by 5.24 points on mean late D. These runs cannot separate the effects of eliminating misrouted writes, reducing mixed windows and dropping some correctly routed examples.

## Most gains occurred after the first visible frame

We grouped the 48k D forecasts by how long the current board had been visible at the **end of the input**. This is an additional descriptive count on the same open examples.

| Recording | First frame correct out of 2,048, All → Steady | Other six ages correct out of 12,288, All → Steady |
| --- | ---: | ---: |
| 324 | 222 → 407 | 10,916 → 12,216 |
| 321 | 242 → 368 | 9,688 → 12,188 |

On the second recording, 2,500 of the 2,626 additional correct letters came from the later ages. Steady got only 17.97% right when the board first appeared, compared with 99.19% across the other ages. That first age accounts for 1,680 of its 1,780 errors. The example in the forecast section of the video is at age zero. At 48k All got three of its 16 letters right and Steady got none.

Reproduce these counts with the [age script](../00314-selective/README.md#checks-and-limits) from the experiment directory. Set `OUT` and replace `Pure` with the corresponding folder. The first pair is `exp_00310/Provisional` and `exp_00315/Steady`. The second pair is `exp_00316/All` and `exp_00316/Steady`.

## Verification and limits

The audit checked source inputs, reconstructed the routing sums and update masks, compared the common prefix, checked clocks and inactive states, replayed both runs through tick 1,000 and recounted all saved scores. The closed exam remained sealed. Both recordings use the same starting weights and open evaluation examples. They do not establish how this works from other starting worlds, after a long absence, under variable display timing or with a changing encoder.

Use the project environments and vm-00222, vm-00241, vm-00290, vm-00294, vm-00306 and vm-00308 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00316` matched the source manifest and passed 118 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep the pause fixed. Train through a long stretch without D, then measure D immediately before its return and before any new D updates. Compare visual lookup with the forced D slot so that a retrieval error and a damaged skill are distinguishable. Report accuracy by board age as well as the pooled score.
