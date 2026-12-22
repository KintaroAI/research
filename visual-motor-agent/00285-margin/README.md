# vm-00285 · Require a clear win to take over learning

**Complete · 2026-12-22.** Source `exp/vm-00285` · [Plan](../tasks/00300-margin.md) · [Training](../dev/assignment_train.py) · [Evaluation](../dev/assignment_eval.py) · [Checks](../dev/assignment_check.py) · [Makefile](Makefile)

**Keeping the previous writer until another reduced prediction error by more than 25% lifted mean visit-end joint accuracy from 47.04% to 81.45%.** It stayed above all three thresholds at every scheduled reading from tick 500 through 816,000. The 50% sensitivity run preserved a separate copy for each skill and kept joint above 86% throughout those readings.

[Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00285/videos/forecast.mp4) · [All readings](/home/user/data/research/visual-motor-agent/exp_00285/summary.json)

![Training choices and retained forecasts for the three margins](images/accuracy.png)

## Separate reading and writing

[vm-00281 Three](../00281-third-copy/README.md) assigned an entire episode to whichever predictor best forecast the last eight of its first 24 images. On the third Discs episode a 1.22% advantage was enough to recruit the last available copy. Both reserves then trained on motion. Could fewer handoffs protect the old letter skill?

We changed only the margin required for an episode to change writers. All three copies predicted observations 17–24 from 1–16. Sum the latent and pixel mean squared errors. If the lowest error is strictly below the previous writer's error times one minus the margin, the lowest-error predictor wins. Otherwise the previous writer keeps the episode. The first episode uses the lowest error, breaking ties by slot order. At test time choose independently for each 24-frame history with no margin or previous choice.

All copies started from vm-00241 at 960k including optimizer state. The vm-00222 encoder and decoder stayed frozen. Each arm received 192 D episodes, 480 Discs, 480 A, then 480 D. Each 500-tick episode supplied 469 updates on consecutive new windows. That is 765,408 updates per arm without replay. The boundary of each episode was supplied. The controller had no visit or world labels.

## Assignment

An offer occurs whenever the lowest-error copy differs from the previous writer. Counts below refer to the trajectory in that row. The margin affects later predictions, so the offers can also change.

| Margin | Offers | Kept previous | Discs episodes by copy | Changes within Discs | First use of copy 3 |
| --- | ---: | ---: | ---: | ---: | --- |
| Three, 0% | 232 | 0 | 0 / 280 / 200 | 229 | Discs episode 3 |
| Ten, 10% | 200 | 141 | 0 / 346 / 134 | 56 | Discs episode 7 |
| Quarter, 25% | 191 | 178 | 0 / 340 / 140 | 10 | Discs episode 178 |
| Half, 50% | 96 | 93 | 0 / 480 / 0 | 0 | First A episode |

All three margin runs gave every D episode to the first copy and every A episode to the third. Three had used its first copy for A and its third for the return to D. Each new arm matched the first 194 training episodes of Three, including weights at the shared checkpoints, and the three observed errors at the first different choice.

## Retention

Joint at +7 requires both forecasts correct at a conflicting letter position across 13,349 conflicts on 128 open boards at seven ages. D uses all 14,336 letters. Discs scores count food and poison within two pixels at +8 across four open recordings. The thresholds are 60% joint, 80% D and 45% food together.

| Margin | Joint after D | After Discs | After A | After D returns | Mean | Worst joint | Worst D | Worst food |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Three | 86.51 | 13.46 | 1.44 | 86.75 | 47.04 | 0.97 | 5.24 | 53.76 |
| Ten | 86.51 | 65.56 | 87.03 | 86.73 | 81.46 | 65.56 | 87.98 | 53.91 |
| Quarter | 86.51 | 65.59 | 87.01 | 86.70 | 81.45 | 65.59 | 87.98 | 54.25 |
| Half | 86.51 | 86.51 | 86.99 | 86.70 | 86.68 | 86.24 | 87.98 | 54.25 |

Worst scores use all 40 readings after the first 500 ticks of training, including that first reading. Three missed a threshold 14 times. All margins cleared the four endpoints, gained more than the required ten mean points and had no temporary failures at the scheduled readings. Quarter, the primary arm, gained 34.41 points. The advantage is visible before returning to D. The final joint scores alone are nearly indistinguishable.

**Quarter still lost some A.** At the end of Discs its selector sent 895 of 896 A histories to copy three. Forcing that copy gave 67.11% A, close to the automatic 67.03%. Its experience of motion had changed the weights. After one episode back on A, automatic A rose to 87.58%. Half kept the third copy untouched through Discs and retained the initial 88.09% A.

## Cost, checks and limitations

Each inactive copy still needs 2,699,200 weights, two moments per weight and a step count. The 32-bit weights and moments take 32,390,400 bytes per copy, or 97,171,200 across three, outside vision and working memory. The policy asks all three for short forecasts at each decision. Only the writer learns.

This uses one training stream, one initial state and one RTX 4090. The first Discs handoff had an error reduction of 52.08%. We had seen the approximate size of this advantage when choosing the sensitivity settings. A slightly weaker advantage could keep Half on the wrong task. A new order is needed to assess how often this happens.

The independent audit checked assignments, clocks and input hashes, recomputed 40 decisions per arm from the images and replayed each visit's opening 469 updates with per-parameter AdamW. The 105 tests passed. The closed exam stayed sealed. Use the project environments and the vm-00222, vm-00241, vm-00243, vm-00250 and vm-00281 archives.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

A clean export of `exp/vm-00285` passed 105 tests. Starting with the saved checkpoints and traces, it reproduced every open forecast file, score, chart and video byte for byte. It also replayed the first 469 updates of each visit in each arm with a separate optimizer. The rest of the training stream was not run twice.

## Next

Test an A-first stream. If initially identical copies all struggle with D, even a very small preference for the previous writer might allow D to overwrite A. Check whether the absolute rise in error can identify that case.
