# vm-00203 · Can the joint start keep up with labels through 240k ticks?

**Complete · 2026-12-19.** Source `exp/vm-00203` · [Task 00218](../tasks/00218-joint-long.md) · [Makefile](Makefile) · [Continuation](../dev/joint_long.py) · [Scoring](../dev/joint_long_eval.py)

**Yes, in this two-seed pilot.** After training both halves together for the first 500 batches, giving every subsequent example to the better predictor sustained the division of work through 240,000 ticks. Joint passed all eight forecast comparisons against the labeled control. The closest pass was sensitive to which checkpoints we included.

The table shows accuracy 16 ticks ahead, the percentage of visible targets predicted within two pixels. Means give equal weight to six late checkpoints, four recordings and two seeds. The final two columns show just the last checkpoint. Joint uses recent prediction error for both learning and inference. Known uses the world label for both.

| Rule | Ball mean | Food mean | Ball at 240k | Food at 240k |
| --- | ---: | ---: | ---: | ---: |
| Joint | 79.30 | 28.26 | 82.08 | 31.42 |
| Known | 77.58 | 27.14 | 81.14 | 29.52 |

## What changed with more training?

At 60k the two paths in [vm-00202](../00202-energy/README.md) already chose separate worlds. The weak point was predicting the ball, particularly in the second starting order. In that run accuracy climbed from 3.96% to 79.30%. Joint's two-seed ball average rose from 14.16% to 82.08% and its food average from 11.43% to 31.42%. Both labeled controls also improved. The experiment compares two ways to train and choose a path. It does not establish that either is generally superior.

| Run | Ball at 60k | Ball at 240k | Food at 60k | Food at 240k |
| --- | ---: | ---: | ---: | ---: |
| Joint 1 | 24.36 | 84.85 | 12.55 | 32.08 |
| Joint 2 | 3.96 | 79.30 | 10.30 | 30.76 |
| Known 1 | 21.69 | 83.46 | 11.77 | 28.81 |
| Known 2 | 18.61 | 78.81 | 11.08 | 30.22 |

![Forecast accuracy over time on the same open recordings](images/forecasts.png)

### Did the skills survive a visit to the other world?

Each row averages three cycles of the same training seed after the named world. A row passes if Joint trails Known by no more than three percentage points and reaches the absolute floor for that target. We compare the complete training and inference rules.

| Seed | After | Target | Joint | Known | Gap (points) | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Breakout | ball | 81.22 | 74.98 | +6.24 | Pass |
| 1 | Breakout | food | 28.53 | 28.04 | +0.49 | Pass |
| 1 | Discs | ball | 83.96 | 79.67 | +4.29 | Pass |
| 1 | Discs | food | 28.09 | 26.56 | +1.53 | Pass |
| 2 | Breakout | ball | 76.07 | 76.96 | -0.89 | Pass |
| 2 | Breakout | food | 29.48 | 27.83 | +1.64 | Pass |
| 2 | Discs | ball | 75.94 | 78.71 | -2.77 | Pass |
| 2 | Discs | food | 26.92 | 26.11 | +0.81 | Pass |

**The closest result was ball accuracy after Discs in seed 2.** Joint trailed Known by 2.77 points. Across recordings 1001, 3001, 3002 and 3003 the gaps were −1.98, −2.50, −3.56 and −3.04 points. Dropping the first checkpoint pair increased the mean deficit to 3.86 points and left seven of eight passes. Omitting either later pair kept all eight. The results support a useful unlabeled alternative for these two worlds. The three-point margin is less certain.

## Did the original specialists keep their roles?

Joint assigned every fresh single-world example correctly during the extension. Across the two runs only **12 of 2,835,522** pure training examples went to the other half, all replayed Discs windows. The original roles persisted in all 15 nonoverlapping intervals of 12k ticks in each seed. Over the final 12k only two assignments were wrong, both in seed 1. Neither run met the monopoly criterion.

On the open tests the correct path won at all 24,576 Joint forecast origins across the six later checkpoints. The opposite half on its own scored 0.00% on the other world's target in each run. The small gap against Known on some forecasts persisted even with correct selection.

![Errors in the original assignment every 12k ticks, split by new and replayed windows](images/assignments.png)

Counts are disagreements with the original mapping divided by eligible windows. Lowest interval reports the weakest accuracy across all 15 intervals.

| Seed | World | Rows | Errors, full extension | Errors, final 12k | Correct, final 12k | Lowest interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Breakout | New | 0 / 88,605 | 0 / 5,907 | 100.0000% | 100.0000% |
| 1 | Breakout | Replay | 0 / 625,839 | 0 / 41,540 | 100.0000% | 100.0000% |
| 1 | Discs | New | 0 / 88,605 | 0 / 5,907 | 100.0000% | 100.0000% |
| 1 | Discs | Replay | 11 / 614,803 | 2 / 41,174 | 99.9951% | 99.9927% |
| 2 | Breakout | New | 0 / 88,605 | 0 / 5,907 | 100.0000% | 100.0000% |
| 2 | Breakout | Replay | 0 / 614,331 | 0 / 41,107 | 100.0000% | 100.0000% |
| 2 | Discs | New | 0 / 88,605 | 0 / 5,907 | 100.0000% | 100.0000% |
| 2 | Discs | Replay | 1 / 626,129 | 0 / 41,550 | 100.0000% | 99.9976% |

## Watch the comparison

`~/data/research/visual-motor-agent/exp_00203/videos/joint.mp4` shows the same forecasts at 60k and 240k. Each scene compares reality, Known and Joint. The 64-second video uses seed 1 and the first four regular origins of copy 0 in recording 1001 in both worlds. The tables include both training seeds.

## Next

Test whether an unused third group can learn a new world without a switch signal and without taking work away from either specialist. Compare plain competition and a guarantee of training for a long-idle group with a labeled control using the same smaller groups.

## What the comparison tests

[Joint](../00202-energy/README.md) and [Known](../00201-learning-mask/README.md) use the same [Eight predictor](../dev/latent_wm.py), a fixed seed-211 random partition and 2,056,674 active parameters per half. Half A and half B have separate optimizer states. Each sees the entire picture. The inactive half contributes zero weights to that forecast. The model watches Breakout and moving discs in alternating visits of 2,000 ticks. The absent world pauses. Seed 1 starts in Breakout and seed 2 starts in Discs.

Each update uses the newest 32 frames and seven complete windows drawn with replacement from the history so far. Before learning, each path predicts the final eight observed frames of each window from the first 24. For Joint, both paths trained on the first 500 batches, ending at tick 531 while the first world was still active. Every subsequent row goes to the path with smaller summed squared byte error, ties to A. Replay draws compete again. Known assigns every window by the world of its final frame, A for Breakout and B for Discs. It also gets the true world at inference. No labels enter Joint's choices. Neither arm uses fatigue or forced bursts of training.

The [trainer](../dev/learning_mask.py) takes one AdamW step for each nonempty group on that group's mean loss, at learning rate 0.0003 with zero weight decay. The encoder, transformer and decoder learn together. Joint received 4,000 extra example deliveries at the beginning of its life. During the extension both rules deliver each example to one half. Assignment differences can change how often each optimizer steps.

### Resuming without restarting

The [continuation](../dev/joint_long.py) restores both packed halves, AdamW moments and clocks at 60,000. It checks the original stream and replay hashes, re-creates the full continuous tape, and verifies fingerprints of predictions on a fixed input. Tick 60,001 uses the first mixed window of the next visit. Replay can still draw from all visits before the checkpoint. There is no second joint start. Four runs of 180,000 additional ticks give 720,000 new ticks and 960,000 including the original training.

### Decisions fixed in advance

- **Persistence.** Retain the original A for Breakout and B for Discs mapping. In each seed require at least 95% correct assignments to each world's path separately on fresh and replayed single-world windows over the final 12,000 ticks. The 31 mixed windows at each switch participate in learning. They are excluded from this test and included in the separate 99% monopoly check.
- **Forecasts.** At each checkpoint, test both worlds at 256 regular origins in each of recordings 1001 and 3001–3003. Keep 2001 closed. Joint chooses one half from the last 32 observed frames using the [past-error selector](../00200-automatic-mask/README.md). Both rules predict using the last 24 frames, then feed back predicted latent codes every eight frames. Use deterministic `mode` decoding. Count visible targets within two pixels at +16. Missing detections fail. An absent real ball is excluded.
- **Skill.** At 158/160k, 198/200k and 238/240k, score separately after each most recent world. Give each recording and each cycle equal weight. For every seed, most recent world and target, require Joint to reach Known minus three percentage points. Also require at least 20% for balls and 10% for food. All eight comparisons and the persistence test must pass. The 60k checkpoint is a reference only.

This is a two-seed pilot with one partition. The training seed and starting order change together. Joint was selected using these same seeds in the earlier experiment. The comparison does not establish generalization to new partitions or more similar worlds.

## Forecast checks

Throughout the tables Joint and Known are followed by their seed number. All accuracy columns use percentages. Gap is Joint minus Known in percentage points.

### Each checkpoint

The two checkpoints in each pair follow opposite worlds. Seed 1 sees Breakout first and seed 2 sees Discs first. The table includes the starting checkpoint for context.

| Run | Target | 60k | 158k | 160k | 198k | 200k | 238k | 240k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint 1 | ball | 24.36 | 78.32 | 81.78 | 85.05 | 85.24 | 80.29 | 84.85 |
| Joint 1 | food | 12.55 | 28.22 | 25.39 | 28.42 | 26.81 | 28.96 | 32.08 |
| Joint 2 | ball | 3.96 | 72.87 | 73.86 | 75.44 | 75.05 | 79.50 | 79.30 |
| Joint 2 | food | 10.30 | 22.75 | 27.64 | 27.25 | 30.03 | 30.76 | 30.76 |
| Known 1 | ball | 21.69 | 72.18 | 73.86 | 80.00 | 81.68 | 72.77 | 83.46 |
| Known 1 | food | 11.77 | 26.66 | 24.37 | 29.05 | 26.51 | 28.42 | 28.81 |
| Known 2 | ball | 18.61 | 73.46 | 71.78 | 79.40 | 80.30 | 83.26 | 78.81 |
| Known 2 | food | 11.08 | 22.75 | 25.54 | 28.08 | 27.73 | 27.49 | 30.22 |

### Sensitivity to one cycle

Each column drops a complete checkpoint pair from the comparison. For example, omitting 160k drops 158k and 160k. These are +16 gaps in percentage points. The planned test uses all three pairs.

| Seed | After | Target | Omit 160k | Omit 200k | Omit 240k |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Breakout | ball | +6.29 | +6.83 | +5.59 |
| 1 | Breakout | food | -0.05 | +1.05 | +0.46 |
| 1 | Discs | ball | +2.47 | +4.65 | +5.74 |
| 1 | Discs | food | +1.78 | +2.15 | +0.66 |
| 2 | Breakout | ball | -2.38 | +1.29 | -1.58 |
| 2 | Breakout | food | +1.42 | +1.32 | +2.20 |
| 2 | Discs | ball | -3.86 | -2.18 | -2.28 |
| 2 | Discs | food | +1.22 | +1.64 | -0.42 |

### Which path made the prediction?

Every origin has two forecasts on the same input. For both arms we counted how often the path associated with that world at 60k won on raw pixel error. Only Joint uses that choice. A alone, B alone and Selected are +16 hit rates averaged over the six later checkpoints and the four recordings. A owns the original Breakout role and B the Discs role.

| Run | Target | Raw wins for original half | Origins | A alone | B alone | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint 1 | ball | 6,144 | 6,144 | 82.59 | 0.00 | 82.59 |
| Joint 1 | food | 6,144 | 6,144 | 0.00 | 28.31 | 28.31 |
| Joint 2 | ball | 6,144 | 6,144 | 76.00 | 0.00 | 76.00 |
| Joint 2 | food | 6,144 | 6,144 | 0.00 | 28.20 | 28.20 |
| Known 1 | ball | 6,144 | 6,144 | 77.33 | 0.00 | 77.33 |
| Known 1 | food | 6,144 | 6,144 | 0.00 | 27.30 | 27.30 |
| Known 2 | ball | 6,144 | 6,144 | 77.84 | 0.00 | 77.84 |
| Known 2 | food | 6,144 | 6,144 | 0.00 | 26.97 | 26.97 |

### Other horizons and detector checks

Means use the six later checkpoints. Missed is the percentage of eligible targets with no detection at +16. Centre is the alternate centre-based food score at +16. Area averages the median painted area relative to true area for detected food discs at +16.

| Run | Ball +8 | Ball +32 | Ball missed | Food +8 | Food +32 | Food missed | Centre | Area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint 1 | 90.06 | 55.59 | 10.68 | 70.49 | 4.29 | 5.25 | 28.21 | 1.01 |
| Joint 2 | 86.65 | 44.18 | 12.72 | 70.00 | 4.13 | 4.96 | 27.82 | 1.01 |
| Known 1 | 86.36 | 50.52 | 13.80 | 69.56 | 4.50 | 5.48 | 26.93 | 1.00 |
| Known 2 | 86.60 | 49.68 | 12.87 | 68.62 | 3.78 | 5.05 | 27.03 | 1.00 |

### Updates and switch windows

Each half advances its own clock once per tick with at least one assigned example. Counts include all optimizer steps, even when most of a batch went to the other side.

| Run | A at 60k | B at 60k | A added | B added | A at 240k | B at 240k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint 1 | 59,814 | 58,239 | 179,355 | 179,245 | 239,169 | 237,484 |
| Joint 2 | 59,596 | 59,747 | 179,205 | 179,342 | 238,801 | 239,089 |
| Known 1 | 59,813 | 57,686 | 179,358 | 179,250 | 239,171 | 236,936 |
| Known 2 | 57,661 | 59,786 | 179,202 | 179,348 | 236,863 | 239,134 |

For Joint, count all assignments during the extension. Disagreement means choosing a different path from the one associated with the final frame's world. A window spanning a switch may include mostly observations of the previous world. We show mixed disagreements separately because there is no unique world for these windows. Ties are equal raw errors.

| Seed | Rows | Total | Mixed | Mixed disagreements | Pure disagreements | Ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | newest | 180,000 | 2,790 | 233 | 0 | 0 |
| 1 | replay | 1,260,000 | 19,358 | 1,425 | 11 | 0 |
| 2 | newest | 180,000 | 2,790 | 234 | 0 | 0 |
| 2 | replay | 1,260,000 | 19,540 | 1,492 | 1 | 0 |

## Reproduction

The [Makefile](Makefile) expects the project's CUDA and CPU Python environments. Use a fresh local output folder. These five inputs default to the archived data directory.

| Variable | Input | Contents |
|---|---|---|
| `JOINT` | [vm-00202](../00202-energy/README.md) | ColdC states, events and scores at 60k |
| `KNOWN` | [vm-00201](../00201-learning-mask/README.md) | ColdKnown states, events and scores at 60k |
| `PREVIOUS` | [vm-00199](../00199-routed-mask/README.md) | Original partition, initialization and recording references |
| `TAPES` | [vm-00196](../00196-returns/README.md) | Uninterrupted observations in each world |
| `MIXED` | [vm-00170](../00170-two-worlds/README.md) | Open recording fingerprints and target availability |

Run from this directory. The original RTX 3090 training ran sequentially. A CPU worker used `learning_mask_eval.py --follow` to score checkpoint pairs as they arrived. The following commands score the same saved checkpoints afterward.

```sh
export OUT="$(mktemp -d)"
make prepare
make test
make parity CARD=0
make train CARD=0
make -j4 score THREADS=4
make tables
make check
make media THREADS=4
```

The [GPU checks](../dev/joint_long_parity.py) compare restarted training with uninterrupted training across a synthetic switch. The [grouped update check](../dev/learning_mask_parity.py) compares the optimizer against two independent masked copies. The [training audit](../dev/joint_long_check.py) rebuilds replay and verifies the saved states, decisions, clocks and weights. See `events.json` for all 90 new visits per run, the 15 intervals and the final decision. The [scorer](../dev/joint_long_eval.py) writes `skills.json` including scores and path diagnostics. The [independent recount](../dev/joint_long_recount.py) checks the recorded detections, scores and decisions. Checkpoints, data, logs, source and checksums are archived in `~/data/research/visual-motor-agent/exp_00203/`.
