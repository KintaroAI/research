# vm-00410 · Can smaller updates preserve autonomous cursor control?

**Complete · 2026-12-23.** Source `exp/vm-00410` · [Plan](../tasks/00425-cursor-rates.md) · [Trainer](../dev/command_train.py) · [Evaluation](../dev/command_eval.py) · [Controls](../dev/command_reference.py) · [Verification](../dev/command_verify.py) · [Media](../dev/command_media.py) · [Makefile](Makefile)

**Random 10% still clicked 155 of 180 targets after 32 Discs updates. By 500 updates all four methods scored zero. With practice, every model returned to within five percentage points of its own trained score.**

[Compare decisions from saved pixels](/home/user/data/research/visual-motor-agent/exp_00410/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00410/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00410/summary.json)

![First target, command quality and examples from the saved forecasts](images/accuracy.png)

## Result at a glance

The first four scores are percentages of 180 held-out starts with a successful first click. Taught is after 100k demonstrations. +32 is 32 updates into Discs. Before return is after 100k Discs and 100k Breakout updates with no intervening cursor demonstrations. After 12k is the end of renewed practice.

| Rule | Taught | +32 | Before return | After 12k | Acquired | Retained | Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 100.00 | 0.00 | 0.00 | 100.00 | Yes | No | 6,000 |
| Lower LR | 98.89 | 0.00 | 0.00 | 100.00 | Yes | No | 12,000 |
| Random 10% | 95.56 | 86.11 | 0.00 | 90.56 | Yes | No | 12,000 |
| Random 30% | 95.00 | 0.00 | 0.00 | 98.33 | Yes | No | 6,000 |

Acquisition required at least 80% after teaching and an improvement of at least 30 percentage points from P1. Retention required acquisition, at least 80% before practice resumed and a loss of at most ten points. Recovery reports the first sampled number of new demonstrations within five points of each method's own taught score. A dash means no qualifying check. Thresholds use unrounded scores.

All four acquired the task. None retained it. At the end of 200k updates away, every first-decision command tile was closest to blank across all four methods. The models could no longer issue a usable movement or click command, even when the cursor already sat on the ring.

For a concrete example, select held-out start 8 in the viewer. After 32 Discs updates Random 10% clicks both rings in ten decisions while the other models stall. At 2k return demonstrations, Lower LR gets both rings, Random 10% gets the first and Random 30% moves once. Ordinary still cannot act on this board.

## How quickly did the models learn?

The next three tables count trials with **first click / both clicks** out of 180. The tests use the same held-out layouts without any learning. The first column counts training updates within the named phase.

| Demonstrations | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 32 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 100 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 500 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 6,000 | 17 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 12,000 | 171 / 165 | 31 / 3 | 0 / 0 | 37 / 7 |
| 24,000 | 180 / 180 | 153 / 140 | 9 / 1 | 161 / 150 |
| 48,000 | 180 / 180 | 175 / 173 | 141 / 121 | 167 / 160 |
| 75,000 | 180 / 180 | 176 / 174 | 167 / 161 | 170 / 164 |
| 100,000 | 180 / 180 | 178 / 177 | 172 / 166 | 171 / 166 |

Ordinary was the first to pass 80% at a sampled checkpoint, with 171/180 at 12k. Lower LR and Random 30% passed at 24k. Random 10% reached 141/180 at 48k and first passed at 75k. Its short-term protection came with slower initial learning.

## What changed in the first few Discs updates?

| Updates away | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 180 / 180 | 178 / 177 | 172 / 166 | 171 / 166 |
| 1 | 180 / 180 | 178 / 177 | 171 / 164 | 172 / 167 |
| 2 | 180 / 180 | 180 / 180 | 171 / 164 | 172 / 167 |
| 4 | 176 / 173 | 180 / 180 | 170 / 163 | 172 / 167 |
| 8 | 65 / 18 | 179 / 177 | 170 / 162 | 172 / 167 |
| 16 | 0 / 0 | 0 / 0 | 163 / 151 | 156 / 144 |
| 32 | 0 / 0 | 0 / 0 | 155 / 138 | 0 / 0 |
| 500 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 10,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 100,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 200,000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Random 30% still clicked 156 first targets at +16, then zero at +32. All 720 of its first-decision tiles at +32 were closest to blank. Random 10% was the only method still in control then. It clicked 155 first targets and completed both on 138 starts. At the next check, +500, it too scored zero. We did not measure the exact update at which it failed.

The first 31 training windows mixed the final cursor frames with incoming Discs frames. [vm-00408](../00408-cursor-switch/README.md) also found a collapse when the model saw only complete Discs windows. Here all four methods kept the mixed windows. This test measures update rules under a common transition.

## How much practice brought the skill back?

| Return demos | Ordinary | Lower LR | Random 10% | Random 30% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 32 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 100 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 500 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2,000 | 0 / 0 | 125 / 85 | 57 / 15 | 92 / 43 |
| 6,000 | 175 / 171 | 164 / 156 | 158 / 147 | 170 / 161 |
| 12,000 | 180 / 180 | 180 / 180 | 163 / 154 | 177 / 174 |

No approach produced a successful first click through 500 new demonstrations. At 2k, Lower LR led with 125, followed by Random 30% with 92, Random 10% with 57 and Ordinary with zero. By 6k, Ordinary led with 175. At that point all four had over 87% first clicks. At 6k in initial practice only Ordinary had made any, with 17. The return stream and optimizer histories differed from initial practice, so the comparison cannot isolate the effect of prior cursor knowledge.

## What happened to motion prediction?

We used the open object-center probes at +8 frames, within two pixels. Food and poison have 2,048 examples each, ball 1,005 and paddle 1,024. The first four score columns are percentages. Missing balls counts undetected balls. Other failures can be detections in the wrong place.

| Rule | Update | Food | Poison | Ball | Paddle | Missing balls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 56.84 | 63.43 | 0.00 | 3.52 | 996 |
| Ordinary | 100,000 | 1.07 | 2.93 | 0.00 | 30.57 | 954 |
| Ordinary | 200,000 | 58.89 | 64.79 | 0.00 | 0.49 | 1003 |
| Ordinary | 300,000 | 0.44 | 1.86 | 34.13 | 98.24 | 522 |
| Ordinary | 312,000 | 1.27 | 3.03 | 4.58 | 95.80 | 920 |
| Lower LR | 0 | 56.84 | 63.43 | 0.00 | 3.52 | 996 |
| Lower LR | 100,000 | 4.35 | 10.50 | 0.00 | 10.16 | 990 |
| Lower LR | 200,000 | 65.72 | 69.68 | 0.00 | 0.39 | 1004 |
| Lower LR | 300,000 | 14.01 | 14.60 | 15.32 | 97.66 | 774 |
| Lower LR | 312,000 | 15.58 | 21.34 | 9.45 | 96.97 | 834 |
| Random 10% | 0 | 56.84 | 63.43 | 0.00 | 3.52 | 996 |
| Random 10% | 100,000 | 17.87 | 22.36 | 0.00 | 5.18 | 1001 |
| Random 10% | 200,000 | 64.65 | 69.53 | 0.00 | 0.68 | 1005 |
| Random 10% | 300,000 | 43.70 | 31.64 | 1.79 | 95.80 | 946 |
| Random 10% | 312,000 | 36.67 | 30.08 | 3.38 | 94.14 | 919 |
| Random 30% | 0 | 56.84 | 63.43 | 0.00 | 3.52 | 996 |
| Random 30% | 100,000 | 4.35 | 10.79 | 0.00 | 11.62 | 992 |
| Random 30% | 200,000 | 65.53 | 69.97 | 0.00 | 0.39 | 1005 |
| Random 30% | 300,000 | 15.77 | 15.92 | 14.83 | 97.85 | 780 |
| Random 30% | 312,000 | 9.52 | 16.46 | 9.55 | 97.27 | 839 |

At 300k, learning the ball required ten percentage points above both the 200k score and copying the last frame (0.60%). The cutoff was 10.60% for every method. Ordinary, Lower LR and Random 30% cleared it. Random 10% scored just 1.79% despite locating the paddle on 95.80% of cases. No method both retained cursor control and learned the ball. Interference also ran in the other direction. After 12k new cursor demonstrations, Ordinary fell from 34.13% to 4.58% on the ball.

As a separate observation, the same open evaluator also checked the original A letter rule at +7 on 14,336 letters. All four started at 87.11%. At 300k, Random 10% still scored 85.87%, Lower LR 67.73%, Random 30% 66.00% and Ordinary 3.85%. The old letter skill and the recently learned cursor skill behaved very differently. The A score was outside the planned success criteria.

## What did the models draw?

Closer counts first actions toward the target. Familiar counts first clicks on the 180 matched starts and Click ready counts C on 36 already aligned boards. Comparing readable first commands with moves toward the ring helps distinguish an unreadable command from a readable mistake.

| Rule | Update | Clear | Blank | Readable | Closer | First | Both optimal | Familiar | Click ready |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 100,000 | 720 | 0 | 180 | 180 | 180 | 180 | 180 | 36 |
| Ordinary | 100,008 | 419 | 16 | 97 | 97 | 65 | 18 | 81 | 36 |
| Ordinary | 100,016 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordinary | 100,032 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordinary | 100,500 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordinary | 300,000 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Ordinary | 306,000 | 708 | 0 | 179 | 179 | 175 | 164 | 177 | 36 |
| Ordinary | 312,000 | 720 | 0 | 180 | 180 | 180 | 180 | 180 | 36 |
| Lower LR | 100,000 | 719 | 0 | 180 | 180 | 178 | 177 | 180 | 36 |
| Lower LR | 100,008 | 716 | 0 | 179 | 179 | 179 | 176 | 180 | 36 |
| Lower LR | 100,016 | 0 | 702 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lower LR | 100,032 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lower LR | 100,500 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lower LR | 300,000 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Lower LR | 306,000 | 696 | 0 | 173 | 169 | 164 | 139 | 179 | 36 |
| Lower LR | 312,000 | 720 | 0 | 180 | 180 | 180 | 177 | 180 | 36 |
| Random 10% | 100,000 | 712 | 0 | 179 | 176 | 172 | 156 | 180 | 36 |
| Random 10% | 100,008 | 714 | 0 | 179 | 176 | 170 | 158 | 180 | 36 |
| Random 10% | 100,016 | 703 | 0 | 176 | 173 | 163 | 144 | 180 | 36 |
| Random 10% | 100,032 | 698 | 0 | 175 | 168 | 155 | 127 | 179 | 36 |
| Random 10% | 100,500 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random 10% | 300,000 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random 10% | 306,000 | 685 | 0 | 172 | 168 | 158 | 140 | 177 | 36 |
| Random 10% | 312,000 | 699 | 0 | 174 | 172 | 163 | 153 | 180 | 36 |
| Random 30% | 100,000 | 717 | 0 | 179 | 178 | 171 | 166 | 180 | 36 |
| Random 30% | 100,008 | 717 | 0 | 179 | 178 | 172 | 167 | 180 | 36 |
| Random 30% | 100,016 | 668 | 3 | 169 | 169 | 156 | 144 | 179 | 36 |
| Random 30% | 100,032 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random 30% | 100,500 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random 30% | 300,000 | 0 | 720 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random 30% | 306,000 | 704 | 0 | 176 | 174 | 170 | 155 | 179 | 36 |
| Random 30% | 312,000 | 716 | 0 | 179 | 177 | 177 | 166 | 180 | 36 |

## What counts as success?

We reused the [cursor puzzle](../00407-cursor/README.md), its exact reader and fixed open tests. A frozen Transformer sees 24 grayscale frames and forecasts eight. It can move one cell or click only by drawing U, D, L, R or C in the top-left tile. Three of the first four predicted tiles must agree. We read the full alphabet plus blank, reject ties and require an RMS error at most 20% of the ink contrast. An invalid command spends a decision. The simulator returns the actual outcome, including the new target after a hit. The model receives no coordinates or teacher corrections.

Each trial starts with 24 copies of the board with no command. The main score counts first targets clicked within 12 decisions on 180 withheld ordered pairs. The next target grants 12 more decisions with history preserved. Both optimal means finishing both legs without any extra moves. A shortest path in either order counts. The second legs reuse 104 distinct reserved pairs. Some intermediate positions can be familiar. Separate checks use 180 matched training pairs and 36 boards already aligned for a click. No held-out pair appeared in demonstrations, even as an intermediate state or a spawn. We used no training replay, no world labels and no closed exam.

For the first decision, Clear counts the individual readable command tiles and Blank counts unique nearest matches to blank, each out of 720. The remaining tiles include unclear marks and other letters. Readable counts valid first actions out of 180 after voting. All checks are separate frozen rollouts. The viewer shows a fixed subset of trials with scores computed on the full test.

## Weight updates

The first three numbers are total selections per parameter over 312,000 updates. All parameters were selected at least once. The last four columns measure net Euclidean displacement from the 100k weights, as a percentage of their norm. The offsets count elapsed updates since initial cursor training ended.

| Rule | Min | Mean | Max | +8 | +32 | +500 | +200k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 312,000 | 312,000 | 312,000 | 0.899 | 2.286 | 4.263 | 28.649 |
| Lower LR | 312,000 | 312,000 | 312,000 | 0.262 | 0.745 | 1.693 | 14.111 |
| Random 10% | 30,349 | 31,200 | 32,077 | 0.039 | 0.147 | 1.294 | 10.009 |
| Random 30% | 92,333 | 93,600 | 94,900 | 0.156 | 0.609 | 2.226 | 16.512 |

At +32 the weights had moved 0.147% for Random 10% and 0.609% for Random 30%. By +500 even Random 10% had moved 1.294% and lost all usable commands. Redrawing the subset at every update slowed change without leaving any permanently protected weights. Net distance alone cannot identify the changes responsible for the loss.

## Setup and limits

All four runs used the same [P1 predictor](../00241-discs/README.md) and [frozen vision](../00222-duration/README.md). We assembled Ordinary from authenticated [original snapshots](../00407-cursor/README.md), the exact Mixed continuation in [vm-00408](../00408-cursor-switch/README.md) and [extended recovery](../00409-cursor-return/README.md). We trained the other three from P1 with fresh Adam state.

- Ordinary and Lower LR updated every weight at 0.00003 and 0.00000921758757463284 respectively.
- Random 10% and Random 30% updated 269,920 and 809,760 weights at 0.00003. At each step we ranked fresh independent random values with the same generator seed 41801 in both runs. Unselected weights, moments and clocks paused. All weights contributed to every prediction and gradient.
- The original teaching stream used seed 42202, the return stream seed 42203, the held-out split seed 42201. The first 50 Discs clips and the first 50 Breakout clips were from vm-00402. Each cursor decision added eight video frames. Each motion update added one. All methods used the same data order, no replay and the same unweighted latent plus pixel losses.

The 4090 ran Ordinary and both random-update models. The 3090 ran Lower LR and all frozen evaluations. The two random methods are the cleanest direct comparison. Training card, optimizer histories, unequal initial skill levels and one shared sequence limit generalization. Behavioral failure cannot tell us whether an internal navigation strategy was erased.

## Reproduction

Use the project CPU and GPU environments with archives for vm-00222, vm-00241, vm-00402 and vm-00407, plus vm-00408 and vm-00409. The training code uses the [same Transformer](../dev/latent_wm.py), [frozen vision](../dev/shared_vision.py) and [Adam implementation](../dev/salience.py) as the previous study. The Makefile runs the checks after training. In production the two cards could evaluate completed snapshots and train other runs concurrently. No training process saw a test result.

```sh
export OUT="$(mktemp -d)"
make test run CARD=1 EVAL_CARD=0
```

Card 1 is the 4090. Card 0 is the 3090. We saved the four command tiles for every decision plus all eight forecast frames for four fixed starts per checkpoint. We independently reconstructed all 42,768 test trajectories from the command tiles, checked their input histories and recounted the scores.

We checked 312,000 training rows per new run and independently reconstructed six Adam updates per run, including switches. We checked paired masks, their generator states, clocks and frozen vision. All 27 Ordinary checkpoints reproduced the corresponding prior trajectories. The [motion checks](../dev/command_motion.py) used two inference paths and an independent pixel recount. [Detailed motion scores](/home/user/data/research/visual-motor-agent/exp_00410/motion.json) and [weight movement](/home/user/data/research/visual-motor-agent/exp_00410/movement.json) are in the archive.

A clean export of `exp/vm-00410` matched the source manifest and passed 113 tests. We checked the reproduction commands. From saved weights, the export reproduced the rollout archives, scores, chart, viewer and video byte for byte. This check did not repeat training.

## Next

Before training again, check the existing command pixels for a weak directional signal. On the same held-out starts, rank U, D, L, R and C by template distance even when blank wins. Measure whether the top choice would move toward the ring more often than when the predicted tiles are shuffled across boards. Count ties separately and keep the real click test unchanged. This can reveal a weak signal in the output. A negative result would still leave open whether an internal strategy survived.
