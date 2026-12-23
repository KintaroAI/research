# vm-00390 · Fresh feedback halved the error after a world change in the inputs

**Complete · 2026-12-22.** Source `exp/vm-00390` · [Plan](../tasks/00405-lagfive.md) · [Timing](../dev/lagfive.py) · [Independent audit](../dev/lagfive_check.py) · [Original training](../dev/strideeight.py) · [Movie](../dev/lagfive_media.py) · [Makefile](Makefile)

On one recording, using the latest available prediction errors cut overall pixel error by 12.49% with Greedy and 12.07% with a switching margin. Almost all of the savings came from the 476 windows where the world had changed during the observations and then stayed the same throughout the targets.

[Watch the 45-second explanation](/home/user/data/research/visual-motor-agent/exp_00390/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00390/summary.json)

![The forecast clock and the effect of delaying feedback by one eight-tick block](images/accuracy.png)

## Test the delay without retraining

[vm-00389](../00389-livecost/README.md) found that around 11% of live forecasts crossed a transition, accounting for about 35% of the squared pixel error. The sparse 16-tick schedule made the choice of supplier eight ticks before issuing a forecast. Could the age of that evidence matter?

We used [vm-00385](../00385-strideeight/README.md), which already issued one forecast every eight ticks on recording 324. At each time we have all five original predictions' measured errors. We change only which prediction is delivered. All training decisions, weights, input frames and forecast times are identical within each comparison. Neither router sees a world label. The simulation assumes the delivered forecast has no influence on the inputs.

* **Immediate** reproduces the actual supplier. After observing frame 40 the router can score predictions of frames 33–40. It uses that evidence to select the model predicting 41–48.
* **Delayed** releases every comparison eight ticks later. At frame 40 the latest available result covers frames 25–32. The choice for 41–48 uses that older evidence. The five models making predictions are still the current ones.
* T1 supplies the initial forecast at tick 24. With the delay it also supplies the forecast at 32. At the first available comparison both policies take the lowest sum of latent and pixel mean squared errors, breaking ties by index. Greedy repeats that choice. Quarter subsequently switches only for a reduction over 25%. Both schedules consume the same sequence of comparisons in order, offset by one block.

## All deliveries on the eight-tick clock

Mean pixel squared error uses the original floating-point losses, averaged over all eight target frames and multiplied by 1,000. Lower is better. Reduction is relative to Delayed. Other supplier counts forecasts for which the two schedules disagree. Hindsight is a diagnostic lower bound obtained by choosing among all five forecasts after seeing the answer.

Pure windows cover a single visit. Context windows include a change among the 24 observed frames, with the last input and all eight targets in a single visit. Target windows include a switch at the first target or later in the eight-frame forecast. A change in the targets takes priority over a change in the inputs. These groups use offline labels only.

| Policy | Window | Count | Other supplier | Delayed | Immediate | Reduction | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | All | 5,997 | 750 | 16.406 | 14.358 | +12.49% | 12.476 |
|  | Pure | 5,351 | 535 | 11.772 | 11.712 | +0.51% | 11.630 |
|  | Context | 476 | 201 | 47.861 | 22.702 | +52.57% | 15.101 |
|  | Target | 170 | 14 | 74.210 | 74.278 | -0.09% | 31.739 |
| Quarter | All | 5,997 | 228 | 16.501 | 14.510 | +12.07% | 12.582 |
|  | Pure | 5,351 | 59 | 11.736 | 11.688 | +0.41% | 11.643 |
|  | Context | 476 | 167 | 49.459 | 24.919 | +49.62% | 15.187 |
|  | Target | 170 | 2 | 74.216 | 74.181 | +0.05% | 34.876 |

Both policies satisfied the planned test of lower all-window and context-only costs. Context windows accounted for 97.48% of the net decrease in total squared error under Greedy and 97.82% under Quarter. These fractions weight each group's mean change by its count. On pure windows the gain was only 0.51% or 0.41%. For changes during the targets, Greedy got 0.09% worse and Quarter improved by 0.05%.

The two clocks produced the same total number of supplier switches, 750 for Greedy and 228 for Quarter. Shifting when the changes happened was enough. In Quarter the schedules disagreed on 167 of 476 context clips, compared with only 59 of 5,351 pure clips. In a follow-up count, immediate feedback reduced error on all 167 context clips where the Quarter suppliers differed. For Greedy it reduced error on 189 of the 201 such clips and increased it on 12.

## Same issue times as the 16-tick experiments

These rows take the forecasts issued at 24, 40, 56 and every 16 ticks thereafter. They reuse the eight-tick training trajectories. They compare feedback delays on the same questions as the sparse schedule, without changing the decision rate or skipping training updates.

| Policy | Window | Count | Other supplier | Delayed | Immediate | Reduction | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | All | 2,999 | 383 | 16.510 | 14.405 | +12.75% | 12.488 |
|  | Pure | 2,673 | 276 | 11.806 | 11.721 | +0.72% | 11.637 |
|  | Context | 233 | 99 | 47.279 | 21.113 | +55.34% | 15.302 |
|  | Target | 93 | 8 | 74.632 | 74.731 | -0.13% | 29.891 |
| Quarter | All | 2,999 | 113 | 16.549 | 14.558 | +12.03% | 12.597 |
|  | Pure | 2,673 | 30 | 11.744 | 11.699 | +0.38% | 11.645 |
|  | Context | 233 | 83 | 48.471 | 23.361 | +51.80% | 15.551 |
|  | Target | 93 | 0 | 74.682 | 74.682 | +0.00% | 32.581 |

The result held on these common issue times. They are a subset of the first table and provide no additional replication.

## What remains open

The immediate condition already existed. This comparison measures the cost of imposing a delay on that system. It does not establish what a 16-tick learner would achieve if it started scoring every eight ticks. The training runs shared a recording, pretraining, frozen vision and the new D task. They used no replay. There are no alternate letter scores here. The recorded costs measure pixel accuracy and the closed exam stayed sealed.

Across [20 training studies](../00387-fiveatlas/README.md), our strongest evidence for individual retention came from one update every 16 ticks with a 25% switching margin. That schedule protected A on three models in each of three uninterrupted recordings. [Changing just the reader](../00388-readfive/README.md) turned one failed open run into a pass but pixel-only routing hurt five of six live runs. Faster delivery of the existing combined error is the more promising next test.

## Verification

The independent audit checked all three input hashes against the release manifests, reproduced original and delayed suppliers, checked every update time, writer and logged loss, and recomputed all costs and counts on both clocks. All 24 tests passed.

From this directory with the project environments and archives vm-00309 and vm-00385, run

```sh
export OUT="$(mktemp -d)"
make test run
```

This CPU-only analysis uses the recording labels in stream.npz and the two original training.npz files. All three must match their source manifests.

A clean export of `exp/vm-00390` matched the source manifest and passed 24 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Keep training decisions and gradients every 16 ticks. Independently score forecasts every eight ticks to choose the next supplier. Compare the same weights and questions with the existing 16-tick reader. Test first on the three known streams and then on a longer unseen ordering that starts with D. Record retention before any return to A.
