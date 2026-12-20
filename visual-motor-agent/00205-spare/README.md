# vm-00205 · Can repeated prediction errors recruit a spare specialist?

**Complete · 2026-12-20.** Source `exp/vm-00205` · [Task 00220](../tasks/00220-spare.md) · [Trainer](../dev/spare.py) · [Trigger](../dev/spare_plan.py) · [Makefile](Makefile)

**The trigger found Orbit in both seeds, but C never won an example on its own.** The first opportunity began on the 48th observation in Orbit. All 268 overrides across both seeds went to windows entirely in Orbit. C received 144 optimizer steps in seed 1 and 124 in seed 2. It received no replay. With labels, C received more than 52,000 optimizer steps per seed.

**The two existing groups learned to cover three worlds.** A kept Breakout. B kept Discs and made almost every Orbit forecast. Both automatic rules preserved the two old skills. Adding the trigger changed Orbit accuracy by −0.49 percentage points in seed 1 and +0.54 in seed 2. Neither rule recruited C. The labeled control also missed one skill threshold.

The 48-second video is at `~/data/research/visual-motor-agent/exp_00205/videos/spare.mp4`. It shows the same four examples per world for each rule in seed 1 at 340k.

## First stage with labels

Both starting models reproduced vm-00203's frozen scores exactly after adding C. Each group then learned from its own world. We finished the labeled stage and independently recounted all 216 recording files before running the automatic rules.

| Seed | Ball 240k | Ball late | Food 240k | Food late | Square 240k | Square late | Lowest raw win rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 83.46% | 87.77% | 28.81% | 31.81% | 0% | 18.12% | 97.96% |
| 2 | 78.81% | 85.89% | 30.22% | 31.15% | 0% | 23.88% | 99.05% |

Late accuracy is the mean of 334k and 340k, 16 ticks ahead within two pixels. The last column takes the worst of six single-world assignment rates (three worlds, new and replayed examples) in the final 12k. It uses the raw prediction errors recorded before every update, even though labels determined the actual updates.

Both old scores improved in both seeds. The spare learned to predict Orbit under labels, but only seed 2 met the 20% square criterion. **The control failed the two-seed skill test.** We preserved the planned comparison to diagnose whether C acquires the new world without labels. Even if both automatic rules meet their own thresholds, the failed control rules out a full success claim.

## How the automatic rules compared

Accuracy is the percentage of visible targets predicted within two pixels at +16, averaged over the last two checkpoints. The changes are percentage points from each seed's restored state (Δ240) and each branch just before Orbit (Δ244). The final column gives the first measured checkpoint at which the selected predictor reached 20% on the square.

| Run | Ball | Food | Square | Ball Δ240 | Food Δ240 | Ball Δ244 | Food Δ244 | First square ≥20% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Known 1 | 87.77 | 31.81 | 18.12 | +4.31 | +3.00 | +4.11 | +1.54 | Never |
| Plain 1 | 86.63 | 29.69 | 20.31 | +3.17 | +0.88 | +3.86 | -0.54 | 340000 |
| Novel 1 | 87.03 | 29.57 | 19.82 | +3.56 | +0.76 | +4.26 | -0.66 | 328000 |
| Known 2 | 85.89 | 31.15 | 23.88 | +7.08 | +0.93 | +1.44 | +0.88 | 334000 |
| Plain 2 | 84.90 | 31.74 | 24.27 | +6.09 | +1.51 | +1.14 | +1.66 | 328000 |
| Novel 2 | 85.05 | 31.62 | 24.80 | +6.24 | +1.39 | +1.29 | +1.54 | 328000 |

Plain cleared the forecast criteria in both seeds. Novel missed the 20% square threshold in seed 1 with a final mean of 19.82%, despite reaching 20.02% at 328k. Neither automatic rule lost three points on any familiar world or trailed Known by three points on any target. Across the two seeds, Plain averaged 22.29% on Orbit and Novel 22.31%. This pilot gives no evidence of an accuracy advantage from the trigger.

![Accuracy at each checkpoint for Breakout, Discs and Orbit](images/forecasts.png)

## Did the rule detect the new world?

The thresholds were 1,480,074 and 8,182,749 for A and B in seed 1, and 1,498,328 and 8,293,088 in seed 2. These are sums over eight frames of squared grayscale byte errors. In the 4k old-world lead-in, both groups exceeded their thresholds together on 212 and 184 ticks, respectively. Those errors never persisted long enough to open an opportunity.

The following counts cover the whole 88k period in which the trigger was enabled, including the lead-in. A mixed window contains observations from two visits. The table counts how often surprise led to an intervention.

| Seed | Source | Windows | Surprising | Starts | Assigned to C by trigger |
|---|---|---:|---:|---:|---:|
| 1 | Breakout or Discs only | 59,070 | 2,356 | 0 | 0 |
| 1 | Mixed | 1,364 | 590 | 0 | 0 |
| 1 | Orbit only | 27,566 | 2,974 | 2 | 144 |
| 2 | Breakout or Discs only | 59,070 | 2,072 | 0 | 0 |
| 2 | Mixed | 1,364 | 633 | 0 | 0 |
| 2 | Orbit only | 27,566 | 2,867 | 4 | 124 |

The trigger assigned C only 0.52% and 0.45% of the available all-Orbit new windows. Both first starts counted 31 mixed windows among the 48 required surprises. The first forced example was entirely in Orbit, but the detection itself used evidence of the switch. The two seeds share a schedule, so these starts do not establish that the rule would detect gradual novelty.

| Seed | First forced tick | Last forced tick | Steps for C | Why it ended |
|---|---:|---:|---:|---|
| 1 | 244,048 | 244,147 | 100 | Limit reached |
| 1 | 256,063 | 256,106 | 44 | Surprise ended |
| 2 | 244,048 | 244,147 | 100 | Limit reached |
| 2 | 244,557 | 244,558 | 2 | Surprise ended |
| 2 | 245,057 | 245,059 | 3 | Surprise ended |
| 2 | 251,564 | 251,582 | 19 | Surprise ended |

### Why did the opportunities stop?

On the first visit, B already had the lowest error on 1,955 and 1,967 of 1,969 all-Orbit new windows. Replay also remained competitive. Novel gave B 35,546 and 35,887 all-Orbit replay examples over the two continuations, and C received zero in either. B could improve on Orbit while C waited.

In Novel, joint surprises on all-Orbit new windows fell from 519 to 128 between the first and last visits in seed 1, and from 513 to 90 in seed 2. In Known, where A and B received no all-Orbit updates, **every** one of the 31,504 all-Orbit new windows in each seed surprised both groups. This is consistent with the incumbents adapting fast enough to turn off the trigger. The experiment did not isolate replay's contribution.

## Who learned and who predicted?

The bars separate pre-update winners from actual training assignments. The final columns show the new and replayed single-world windows during the final 12k ticks. Only the raw winners matter for the automatic rules in that period. Known always trains and predicts with labels.

![Raw and assigned groups by visit and rates in the last two cycles](images/assignments.png)

For both automatic rules, C won zero of 800,000 training examples per continuation even counting mixed windows. Every other one-to-one mapping also had at least one 0% cell. The best by summed shares in both seeds assigned A to Breakout, C to Discs and B to Orbit. All single-world new Breakout and Discs examples in the final 12k went to A and B respectively. The only discrepancies on old-world replay were three Discs examples per automatic rule in seed 1.

With labels, C first won at least 95% of single-world new Orbit examples by raw error on visit 8 (288k) and visit 6 (276k). Without labels, it never did. These are the optimizer steps added during each continuation. A group advances at most once per tick even when it wins several examples.

| Run | Updates A | Updates B | Updates C |
|---|---:|---:|---:|
| Known 1 | 99,294 | 99,231 | 52,289 |
| Plain 1 | 99,307 | 99,797 | 0 |
| Novel 1 | 99,307 | 99,797 | 144 |
| Known 2 | 99,254 | 99,243 | 52,446 |
| Plain 2 | 99,259 | 99,807 | 0 |
| Novel 2 | 99,260 | 99,804 | 124 |

### Frozen predictions

Each entry below is a percentage of 2,048 frozen starting points in one world across the two late checkpoints. These are raw winners on past observations. The entries for Known show what competition would have selected.

| Run | A on Breakout | B on Breakout | B on Discs | B on Orbit | C on Orbit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known 1 | 100.00 | 0.00 | 100.00 | 1.03 | 98.97 |
| Plain 1 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| Novel 1 | 100.00 | 0.00 | 100.00 | 99.95 | 0.00 |
| Known 2 | 100.00 | 0.00 | 100.00 | 0.10 | 99.90 |
| Plain 2 | 100.00 | 0.00 | 100.00 | 99.76 | 0.00 |
| Novel 2 | 100.00 | 0.00 | 100.00 | 99.80 | 0.00 |

For each automatic run, forcing the original paths A and B on their own worlds yielded the same ball and food scores as the selector. On Orbit, forcing B reproduced the selector's square hit rate to the reported precision. C alone scored 0% on Orbit in every automatic run at the late comparison and never reached 20% at any measured checkpoint. Among the labeled C paths, only seed 2 reached 20%, at 334k.

## Next

If the goal is forecasting, Plain is the simpler candidate here. It learned the new motion while preserving the two old skills. To test **recruitment**, keep the same detector and change what happens after it fires. Let C retain a short sequence of the examples that triggered it and give C the replay draws from that sequence. Keep the total batch size fixed. Compare with Novel to see whether C starts winning later examples without help. This would test whether it needs repeated exposure before a practiced group absorbs the new world.

## Detection and horizon checks

Average percentages over the same final two checkpoints. Missing detections count as failed predictions. RMSE is root mean squared pixel error in gray levels. Copying the last frame gave 0% on Orbit at all three horizons.

| Run | Target | +8 | +16 | +32 | Missing at +16 | RMSE at +16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Known 1 | ball | 92.39 | 87.77 | 66.78 | 8.47 | 6.93 |
| Plain 1 | ball | 92.13 | 86.63 | 66.68 | 8.81 | 6.91 |
| Novel 1 | ball | 91.98 | 87.03 | 67.48 | 8.42 | 6.94 |
| Known 2 | ball | 92.19 | 85.89 | 56.26 | 7.33 | 7.38 |
| Plain 2 | ball | 91.79 | 84.90 | 55.17 | 7.82 | 7.39 |
| Novel 2 | ball | 91.64 | 85.05 | 55.57 | 7.53 | 7.41 |
| Known 1 | food | 73.85 | 31.81 | 5.05 | 4.54 | 21.86 |
| Plain 1 | food | 71.19 | 29.69 | 4.10 | 4.69 | 22.20 |
| Novel 1 | food | 70.90 | 29.57 | 4.00 | 4.66 | 22.15 |
| Known 2 | food | 74.32 | 31.15 | 4.54 | 3.49 | 21.70 |
| Plain 2 | food | 74.88 | 31.74 | 5.05 | 3.49 | 21.66 |
| Novel 2 | food | 74.83 | 31.62 | 4.93 | 3.37 | 21.65 |
| Known 1 | square | 56.35 | 18.12 | 4.93 | 3.56 | 25.41 |
| Plain 1 | square | 58.40 | 20.31 | 6.10 | 1.27 | 24.86 |
| Novel 1 | square | 59.18 | 19.82 | 5.18 | 1.17 | 24.89 |
| Known 2 | square | 64.11 | 23.88 | 2.54 | 4.83 | 22.22 |
| Plain 2 | square | 63.33 | 24.27 | 6.59 | 1.95 | 24.20 |
| Novel 2 | square | 62.60 | 24.80 | 5.86 | 2.20 | 24.12 |

## Why repeat the test with a larger model?

In [vm-00204](../00204-recruit/README.md) the three groups shared the same total parameter budget as two groups. Each had only 1,371,116 active weights. At 240k both Breakout paths output one identical +16 frame across 1,024 different starting points. An inactivity rule also gave the spare most of its forced assignments on familiar worlds.

We changed two things. First, we kept both successful labeled [vm-00203](../00203-joint-long/README.md) paths intact and added a third of the same size. Second, we used sustained errors from **both** incumbents to decide when to give the spare a turn. Plain competition at this same size provides the comparison for the trigger.

## Starting state and continuations

Both original groups run in the same Eight architecture as before. A uses one random half of the weights and B uses the complementary half. We restored A and B from `LongKnown_s1` and `LongKnown_s2` at 240k, including AdamW moments, clocks and the complete replay history. A had trained on Breakout and B on Discs. The new C uses A's connection pattern and independently initialized values, PyTorch seed 220000 plus the training seed. It shares no trainable weights or optimizer state with either old group.

Each path uses 2,056,674 active parameters. Keeping C separately raises total storage for trainable weights by 50% to 6,170,022. One selected path supplies the entire forecast. We also scored each path separately. During selection all three predict the last eight observations from the previous 24, with the lowest summed squared error in grayscale bytes winning. Ties favor A, then B, then C. Keep the selected path for the entire rollout.

Each seed has three 100k continuations from that same checkpoint. Each tick adds a new 32-frame window and draws seven replay windows uniformly from all observed windows, including those spanning a switch. Assign all examples before an update. Each group takes one optimizer step on the mean loss of its examples if it received any. The worlds, visits and replay origins are identical across branches within a seed.

- From 240k to 244k, continue the original order in 2k visits. Seed 1 starts with Breakout, seed 2 with Discs.
- Introduce Orbit at tick 244,001. A 9 × 9 square moves on a circle. The training world resamples its radius, centre, direction, speed and phase every 500 Orbit observations.
- Repeat Orbit and the same two familiar worlds in order for 16 cycles. Every visit lasts 2k ticks. Worlds pause while absent. The model sees 32k Orbit frames by 340k.
- From 328,001 through 340k, remove all automatic intervention. Evaluate who wins on these last two cycles.

### Rules

| Rule | Who learns | Who predicts |
|---|---|---|
| Known | A for Breakout, B for Discs, C for Orbit, by the world of each window's last frame | The same label |
| Plain | The raw winner on each example | The raw winner |
| Novel | The raw winner, with short opportunities for C on the newest example only | The raw winner |

The automatic branches see no label, arrival time or switch signal. Only Novel designates C as the spare. All replay is competitive in these branches. Known ran first in both seeds. We scored and audited both labeled runs before either automatic rule began.

### When does C get a turn?

1. From the last 40k new examples of the original run, collect the errors of A when A won on raw error and the errors of B when B won. Freeze each group's nearest-rank 95th percentile. No test recording enters calibration.
2. Mark a new example surprising only if **both** old groups exceed their own threshold. Require a full 64-tick history, a surprise now, and at least 48 surprises in those 64 ticks. A switch alone gives at most 31 mixed windows.
3. On the first eligible tick, reserve up to 100 consecutive new examples for C. Stop immediately when C wins naturally or surprise ends. Start opportunities at least 500 ticks apart, even when the first example already goes to C naturally. The [trigger](../dev/spare_plan.py) never changes inference.

### What counts as success?

We measured visible targets within two pixels at +16 on four open recordings (1001 and 3001–3003), 256 starting points each. A missing detection counts as a miss. Average each recording equally, then average the 334k and 340k scores equally within each seed. The final exam stayed closed.

- **Skill** requires at least 20% on the ball, 10% on food and 20% on the square. No score can trail Known by more than three percentage points, and no familiar world can trail its 240k baseline by more than three. Known must also clear the floors and retention checks.
- **Recruitment** requires A, B and C each to win at least 95% of their own world's single-world examples in the final 12k. Test new and replayed examples separately in both seeds. Evaluate the possible alternative assignments as a diagnostic.
- **Advantage** requires Novel to pass both tests, exceed Plain by at least three points on the square in each seed and stay within three points of Plain or better on each old world. These are pilot criteria for two seeds and one fixed partition.

## Reproduction

Run the [Makefile](Makefile) in this directory with the project's GPU and CPU Python environments. `PREVIOUS` points to the [vm-00203](../00203-joint-long/README.md) checkpoints and scores. `TAPES` supplies uninterrupted [vm-00196](../00196-returns/README.md) training frames. `MIXED` supplies [vm-00170](../00170-two-worlds/README.md) open recording fingerprints and visibility. All three default to the archived data directories.

```sh
export OUT="$(mktemp -d)"
make test
make parity CARD=0
make prepare
make labeled CARD=0
make -j4 score-control THREADS=4
make control
make automatic CARD=0
make -j4 score-auto THREADS=4
make tables
make check
make media THREADS=4
```

The original runs used one RTX 3090 and staggered CPU scoring with `spare_forecast.py --follow`. These commands score the same checkpoints after training each stage. The [auditor](../dev/spare_check.py) reconstructs input history, assignment, triggers, weights and optimizer state. The [tables](../dev/spare_eval.py) compare against the previous checkpoints, preserve a separate labeled summary and confirm it is unchanged in the final comparison. The [recount](../dev/spare_recount.py) checks raw detections, selectors and scores. The [media script](../dev/spare_media.py) reproduces the plots and video. The commands write under `$OUT`. The archive is `~/data/research/visual-motor-agent/exp_00205/`.

All 125 tests passed. The [GPU comparison](../dev/spare_model.py) matched three independent models across 166 synthetic batches and 335 updates, including restoration of the original pair, idle C and trained C. The frozen recount covers 600 recording files from 50 sets of checkpoints. We also regenerated the vm-00204 scoring tables and both charts with the shared code and verified byte-for-byte agreement.
