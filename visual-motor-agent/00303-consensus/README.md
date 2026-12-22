# vm-00303 · Seven votes protected D while learning A

**Complete · 2026-12-22.** Source `exp/vm-00303` · [Plan](../tasks/00318-consensus.md) · [Votes](../dev/consensus_inputs.py) · [Training](../dev/consensus_train.py) · [Readout](../dev/consensus_eval.py) · [Audit](../dev/consensus_check.py) · [Makefile](Makefile)

**One misassigned A episode dropped joint accuracy from 86.58% to 9.25%.** Requiring a majority of seven overlapping forecasts kept the same episode in A's slot and joint at 86.55%. Both models finished above 86% after D returned. Looking only at the final score would miss the loss of D during its absence.

[Watch the seven disagreements and forecasts](/home/user/data/research/visual-motor-agent/exp_00303/videos/forecast.mp4) · [Assignments and open readings](/home/user/data/research/visual-motor-agent/exp_00303/summary.json)

![Open accuracy, seven disagreements and retention across all 57 readings](images/accuracy.png)

## Decision

Seven passed all 52 required open readings from 24k onward. Each required at least 60% joint, 80% D and 45% food. Its worst joint exceeded Single's by **85.77 percentage points**, clearing the five-point target. Single failed 20 readings, all during A.

| Primary readout from 24k | Readings passed | Lowest joint | Lowest A | Lowest D | Lowest food |
|---|---:|---:|---:|---:|---:|
| Single | 32/52 | 0.43% | 87.88% | 7.02% | 55.91% |
| Seven | 52/52 | 86.20% | 87.88% | 88.50% | 55.91% |

These are separate minima. Joint requires both A and D answers to be correct on the same position among 13,349 conflicting letters at horizon +7. Food is measured in Discs at +8. Both arms first cleared all three thresholds at 3k.

## Seven differences in 1,632 episodes

We trained on 96k ticks of D, then 240k each of Discs, A and D. The learner received 500-tick episode boundaries without world labels or visit boundaries. A frozen copy of the starting predictor forecast eight frames from 24. A sum of latent and pixel mean squared errors above the [calibrated maximum](../tasks/00315-envelope.md) of 0.03410928 counted as unfamiliar.

Single used the first vote, available at frame 32. Seven used at least four votes out of the seven ending at frames 32 through 38. Both used the same visual key, preferred slots with a matching familiarity history and applied the same [similarity and spare-slot rules](../tasks/00314-familiarity.md). Single reproduced the earlier Full assignments from [task 00316](../tasks/00316-window.md).

All seven disagreements occurred during A. Every time, only the first vote marked the episode unfamiliar. Single sent those episodes to slot 1, previously trained on D. Seven sent all 480 A episodes to slot 3. Both sent all 480 Discs episodes to slot 2 and all 672 D episodes to slot 1.

| Episode end | Single joint before → after | Seven joint before → after | Single D before → after |
|---:|---:|---:|---:|
| 358,000 | 86.58 → 9.25 | 86.58 → 86.55 | 89.65 → 11.63 |
| 418,500 | 9.33 → 1.00 | 86.65 → 86.56 | 11.63 → 7.64 |
| 468,500 | 1.00 → 0.84 | 86.79 → 86.78 | 7.64 → 7.51 |
| 480,000 | 0.84 → 0.58 | 86.55 → 86.60 | 7.51 → 7.32 |
| 493,500 | 0.61 → 0.52 | 86.76 → 86.59 | 7.32 → 7.18 |
| 529,000 | 0.50 → 0.47 | 86.70 → 86.67 | 7.18 → 7.07 |
| 556,000 | 0.47 → 0.46 | 86.66 → 86.68 | 7.07 → 7.02 |

All entries are percentages. Seven's D stayed at 89.65% across every pair. Forcing slot 1 on D in Single also showed the loss, from 89.65% to 11.64% over the first disagreement and 7.35% at the end of A. Changing the forecast selector alone could not restore the original D performance. After one returning D episode, Single's joint rebounded from 0.49% to 86.07%. It finished at 86.37% against Seven's 86.39%.

## Readout and cost

The primary readout, Auto, selects among all three slots, including unused ones. It compares predictions of observed frames 17–24 from frames 1–16, then uses the chosen slot to forecast from all 24. Key, the separate cosine lookup among occupied slots, passed 38/52 readings for Seven and 18/52 for Single. Early on it could not access unused slots that retained the starting skills. At the end of A, Key joint was 86.31% with Seven and 0.62% with Single.

Both arms used the vm-00241 960k weights and optimizer state, frozen vision, 2,683,392 shared values and three sets of 15,808 private values at learning rate 0.0003. Both waited until frame 38 to update on frames 7–38 and then used each latest 32-frame window through frame 500. That gave 463 updates per episode and 755,616 per arm without replay. Each skipped 9,792 early updates. Seven required 9,792 additional frozen forecasts.

## Checks and limits

The audit checked assignments, shared inputs, clocks, idle slots and the common training prefix. It replayed all 463 updates of the first disputed episode in each arm and checked open predictions across 57 readings per arm. All 210 tests passed. The closed exam stayed sealed.

This was one previously tested order with known starts and a seven-frame display cadence. The overlapping votes were correlated. In fact, any one of votes two through seven agreed with the majority on every episode here. This run cannot isolate a benefit of voting over waiting for a later forecast.

Use the project CPU and CUDA environments with the archived vision, checkpoint, motion tape, keys, thresholds, assignments and rate selection listed in the Makefile. From this directory run

```sh
export OUT="$(mktemp -d)"
make test run CARD=0
```

A clean export of `exp/vm-00303` matched the source manifest and passed 210 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Compare each single offset with the majority at the same learning deadline. Change the display duration and start phase to test whether one cheap later forecast still protects D.
