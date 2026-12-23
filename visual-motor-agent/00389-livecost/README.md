# vm-00389 · World changes touched 11% of forecasts and accounted for 35% of pixel error

**Complete · 2026-12-22.** Source `exp/vm-00389` · [Plan](../tasks/00404-livecost.md) · [Analysis](../dev/livecost.py) · [Independent audit](../dev/livecost_check.py) · [Forecast clock](../dev/livefive.py) · [Movie](../dev/livecost_media.py) · [Makefile](Makefile)

Choosing a supplier by the last completed forecast's pixel error alone increased overall error in five of six runs. In every run, most of the gap between actual performance and the best available forecast occurred around changes of world. Often the world had already changed during the observed frames.

[Watch the 54-second breakdown](/home/user/data/research/visual-motor-agent/exp_00389/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00389/summary.json)

![Error share of transitions and alternate supplier costs across all six runs](images/accuracy.png)

## Include the missing forecasts

The [comparison](../00387-fiveatlas/README.md) reported live accuracy when all 32 frames belonged to one world. The [pixel-only reader test](../00388-readfive/README.md) used a fresh 24-frame history for each open question. Would the same error term help choose what to deliver during an uninterrupted recording?

Use the five trained predictors at each instant of [vm-00377](../00377-liveonce/README.md), [vm-00381](../00381-onceagain/README.md) and [vm-00383](../00383-oncefresh/README.md). All five originally forecast the next eight frames from 24 observations, every 16 ticks. The first delivery used T1. At tick 32 the first eight targets became available. The resulting choice supplied the next delivery at tick 40. Every later decision follows the same clock. The last decision has no next forecast in this recording.

**Original** uses the sum of latent and pixel mean squared errors. **Pixels** uses only the pixel term. Both select the best of five at the first comparison, with ties going to the lowest index. Greedy repeats that rule. Quarter subsequently requires more than 25% improvement over the incumbent to switch. Each simulation keeps its own previous supplier. Every training decision, update, weight and forecast remains fixed. The alternative chooses among real forecasts before their answers are known. It assumes that changing the displayed forecast has no feedback on the recorded observations.

## All 2,999 deliveries per run

Numbers are mean squared error in normalized pixels over all eight frames, multiplied by 1,000. Lower is better. We use the unrounded prediction errors that were recorded for every model. The earlier video-based measurements used rounded images. Change is Pixels minus Original. Changed counts deliveries from a different supplier. The switch counts refer to changes from one delivered forecast to the next.

| Seed | Training | Original | Pixels | Change | Changed | Original switches | Pixels switches | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | Greedy | 17.350 | 17.356 | +0.006 | 198 | 758 | 894 | 13.213 |
| 324 | Quarter | 17.187 | 17.306 | +0.119 | 219 | 159 | 167 | 13.426 |
| 321 | Greedy | 17.207 | 17.175 | -0.032 | 190 | 356 | 533 | 13.222 |
| 321 | Quarter | 17.439 | 17.474 | +0.034 | 57 | 180 | 159 | 13.542 |
| 395 | Greedy | 17.543 | 17.571 | +0.028 | 197 | 665 | 838 | 13.262 |
| 395 | Quarter | 17.223 | 17.345 | +0.122 | 103 | 158 | 158 | 13.552 |

Hindsight takes the lowest pixel error among the five whole forecasts for the same clip after seeing its targets. This is a lower bound for selection from these five forecasts. The causal policies never see it.

Pixel-only selection reduced error only under Greedy on recording 321. Quarter got worse on all three. The changes in overall cost were small, even when the identity of the supplier changed often. There is no evidence of a consistent improvement in this image metric. We have no alternate live letter scores from these logs.

## When the error accumulated

Pure windows stay in one world. Context windows contain a switch within the 24 inputs and none from the last input through the eight targets. Target windows include a change from the final observation into the first target or during those targets. A window with both kinds of change goes in Target. Mixed means Context or Target. World labels enter only these offline summaries.

| Seed | Training | Mixed windows % | Mixed error % | Context gap % | Target gap % | Mixed gap % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | Greedy | 10.87 | 35.51 | 62.53 | 32.74 | 95.27 |
| 324 | Quarter | 10.87 | 34.85 | 62.16 | 34.35 | 96.51 |
| 321 | Greedy | 11.00 | 35.81 | 70.48 | 24.92 | 95.41 |
| 321 | Quarter | 11.00 | 34.77 | 68.52 | 24.64 | 93.15 |
| 395 | Greedy | 10.67 | 34.81 | 62.68 | 27.90 | 90.58 |
| 395 | Quarter | 10.67 | 34.67 | 67.22 | 29.52 | 96.74 |

Mixed error divides the original squared error in mixed windows by the total. Gap is the sum of original costs minus the sum of hindsight costs across all clips. Context and Target gap percentages are shares of that gap. Mixed windows account for 90.58–96.74% of the gap. This measures where different forecasts could matter. It does not say a causal router could recover that much.

| Seed | Training | Window | Count | Original | Pixels | Change | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | Greedy | Pure | 2673 | 12.553 | 12.558 | +0.005 | 12.334 |
|  |  | Context | 233 | 49.598 | 49.615 | +0.017 | 16.303 |
|  |  | Target | 93 | 74.434 | 74.432 | -0.002 | 30.757 |
| 324 | Quarter | Pure | 2673 | 12.563 | 12.636 | +0.073 | 12.415 |
|  |  | Context | 233 | 47.452 | 48.137 | +0.685 | 17.363 |
|  |  | Target | 93 | 74.274 | 74.272 | -0.002 | 32.621 |
| 321 | Greedy | Pure | 2669 | 12.410 | 12.366 | -0.045 | 12.205 |
|  |  | Context | 245 | 50.823 | 50.937 | +0.114 | 16.444 |
|  |  | Target | 85 | 70.920 | 70.875 | -0.045 | 35.879 |
| 321 | Quarter | Pure | 2669 | 12.783 | 12.771 | -0.012 | 12.483 |
|  |  | Context | 245 | 49.871 | 50.422 | +0.551 | 17.184 |
|  |  | Target | 85 | 70.180 | 70.180 | +0.000 | 36.305 |
| 395 | Greedy | Pure | 2679 | 12.802 | 12.836 | +0.034 | 12.351 |
|  |  | Context | 231 | 50.923 | 50.906 | -0.017 | 16.085 |
|  |  | Target | 89 | 73.599 | 73.550 | -0.049 | 33.348 |
| 395 | Quarter | Pure | 2679 | 12.595 | 12.625 | +0.030 | 12.461 |
|  |  | Context | 231 | 49.239 | 50.475 | +1.236 | 17.207 |
|  |  | Target | 89 | 73.431 | 73.431 | +0.000 | 36.918 |

Even when the last input and all eight targets were in the same visit, the earlier context could come from another world. For Quarter, those windows cost roughly 47–50 compared with 17–18 for the best available forecast. A change inside the future is harder to anticipate. Some of that error remained even with the answer available for choosing a model.

For an additional timing check, count a context-only clip if its most recent switch happened in the eight frames between choosing the supplier and issuing the forecast. There were 77 of 233, 89 of 245 and 80 of 231 such clips on 324, 321 and 395. They accounted for 67.14–74.36% of the context-only gap across the six runs. The label can change before the pixels make the new rule obvious. This is a reason to test fresher feedback.

## Verification and limits

The audit verified nine input files against their archive manifests, including six training traces and three label sequences. It reconstructed the original writers, deliveries, sparse update times, alternate choices, window categories, switches and costs for 17,994 scored windows. All 30 tests passed. The model and its reader received no world labels or replay. We used saved measurements only. The closed exam stayed sealed.

The recordings and policies are paired. The questions motivated by earlier failures are exploratory. The stored errors let us simulate changing the supplier, with no new learning or closed-loop behavior. A reader operating at every tick could see more recent evidence than this one.

From this directory with the project environments and archives vm-00306, vm-00309, vm-00377, vm-00380, vm-00381 and vm-00383, run

```sh
export OUT="$(mktemp -d)"
make test run
```

Only the original stream.npz and training.npz files and their manifests are needed, plus the project code. The calculation runs on CPU.

A clean export of `exp/vm-00389` matched the source manifest and passed 30 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Use the existing eight-tick recordings to isolate the cost of stale evidence. Keep the forecasts and training identical and compare selecting with feedback available at issue time against using only the previous block of evidence.
