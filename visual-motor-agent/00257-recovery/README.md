# vm-00257 · Does quarter-rate replay hold up for a million ticks?

**Complete · 2026-12-21.** Source `exp/vm-00257` · [Plan](../tasks/00272-recovery.md) · [Training](../dev/recovery_train.py) · [Forecasts](../dev/recovery_eval.py) · [Scoring](../dev/recovery_scores.py) · [Audit](../dev/recovery_check.py) · [Restart check](../dev/recovery_verify.py) · [Makefile](Makefile)

**Quarter-rate AdamW with replay kept the old motion skill for a million letter ticks.** Before the last replay visit it predicted 59.52% of food positions correctly versus 55.96% for fast and slow weights. Shift accuracy was within 0.05 percentage points. The combined fast and slow predictor showed a temporary drop of at least five food points after 15 of the 25 visits. Quarter had none.

[Explore all 25 visits](/home/user/data/research/visual-motor-agent/exp_00257/comparison.html) · [Video of visit 25](/home/user/data/research/visual-motor-agent/exp_00257/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00257/images/accuracy.png) · [Full scores, hits and changes](/home/user/data/research/visual-motor-agent/exp_00257/summary.json)

![Pre-visit accuracy, changes after replay and recovery](images/accuracy.png)

## What we compared

Immediately before visit six, after 240,000 letter ticks, [quarter-rate AdamW](../00254-quarter-replay/README.md) and [fast and slow weights](../00251-dual-replay/README.md) with replay were one food hit apart. We tested whether they would stay close for one million ticks. We also wanted to know how long the [drop immediately after visit 25](../00256-long-replay/README.md) lasted.

Every 40,000 letter ticks we replayed two stored 500-tick Discs episodes. Each visit used a different pair, identical for the two models. We measured the predictors **before replay**, **immediately after** and after **500, 2,000 and 10,000 more letter ticks**. The last 10,000 ticks following visit 25 are separate from the million-tick comparison. Earlier recovery measurements fall inside the regular letter sequence.

- **Quarter** uses ordinary AdamW at 0.0000075.
- **Split** uses AdamW at 0.00003 on the sum of fast and slow weights. Slow weights approach each candidate with a 3,000-update half-life. The remaining fast residual decays with a 1,000-update half-life.
- **Slow** reads Split's slow component alone, rounded to float32. It shares Split's training history.

## Retention between visits

The original fork scored 55.91% on food and 88.09% on letter shifts (A). The early and late columns average pre-visit food scores over visits 6–10 and 21–25. Final scores are immediately before visit 25, when each model had seen one million A ticks plus 24,000 replay ticks. All accuracy columns are percentages.

| Predictor | Min food | Min A | Early food | Late food | Final food | Final A | Protected | Sustained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 56.93 | 87.63 | 60.73 | 58.73 | 59.52 | 89.26 | Yes | Yes |
| Split | 55.76 | 87.04 | 59.16 | 56.50 | 55.96 | 89.31 | Yes | Yes |
| Slow | 55.96 | 87.18 | 59.56 | 56.42 | 55.96 | 89.24 | Yes | Yes |

Protection requires the lowest pre-visit food score within ten percentage points of the fork and the lowest A score within five. For A we used the original measurement times from vm-00256, including the fork, all pre-visit checks and the readings immediately after visits six and 25. Sustained performance requires late food accuracy within five points of the early mean or better.

Quarter passes the direct comparison if it trails Split by at most five points on each measure below. All differences use unrounded percentages.

| Difference in points | Min food | Late food | Final food | Final A |
| --- | ---: | ---: | ---: | ---: |
| Quarter minus Split | +1.17 | +2.23 | +3.56 | -0.05 |
| Absolute difference | 1.17 | 2.23 | 3.56 | 0.05 |

Quarter passed the planned comparison and both models met the protection and sustained performance criteria. Quarter scored higher on food at 23 of the 25 pre-visit checks. At a million letter ticks it had 1,219 hits versus 1,146 for Split on the same 2,048 targets. The 73 extra hits were distributed across all four recordings, with net gains of 19, 19, 21 and 14 respectively. The training histories overlap across visits, so those 23 leads are repeated observations on the same pair of models.

I would use Quarter as the baseline for retention with replay. This comparison changes both the learning rate and the weight update rule, so it cannot isolate the contribution of either one. It also leaves open whether a smaller step alone would preserve the old skill for this long.

## What happened after replay

Changes below are the mean percentage-point difference from each visit’s own pre-replay score across the 25 visits. Positive values indicate gains. The times count subsequent A ticks.

| Predictor | Food After | Food +500 | Food +2k | Food +10k | A After | A +500 | A +2k | A +10k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | +0.21 | +0.23 | +0.33 | +0.32 | +0.10 | +0.00 | +0.04 | +0.12 |
| Split | -5.66 | -2.73 | +0.23 | +0.53 | +0.23 | +0.12 | +0.11 | +0.09 |
| Slow | +0.63 | +0.80 | +0.76 | +0.56 | +0.02 | +0.04 | +0.07 | +0.08 |

We tracked visits with an immediate food decline of at least five points. We counted the first measured return to within two points of the pre-visit score or higher. “Below at 10k” also counts any visit that recovered earlier and fell again.

| Predictor | Drops ≥5 | First by +500 | First at +2k | First at +10k | Never observed | Below at 10k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 0 | 0 | 0 | 0 | 0 | 0 |
| Split | 15 | 1 | 14 | 0 | 0 | 0 |
| Slow | 0 | 0 | 0 | 0 | 0 | 0 |

For the 15 affected Split visits, food accuracy fell by 7.29 points on average immediately after replay. The mean deficit was 3.77 points after 500 shift ticks and 0.08 points after 2,000. Visit 22 was within two points at the first check. The other 14 first met that threshold at 2,000 ticks. All 15 were within tolerance at both the 2,000 and 10,000 checks.

Quarter’s largest immediate drop was 1.51 points, on visit 17. Slow gained at least one food hit immediately after every visit. Even when the combined predictor dipped, the slow component still had the skill. We saw no comparable disruption on shifts. Across all four follow-ups and all three predictors, shift accuracy stayed within 1.02 points of its own pre-visit value.

## Visit 25

Accuracy in percent on the final visit and its follow-up.

| Predictor | Task | Before | After | +500 | +2k | +10k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | Food | 59.52 | 58.89 | 59.03 | 59.08 | 58.74 |
| Split | Food | 55.96 | 44.24 | 51.07 | 55.47 | 56.35 |
| Slow | Food | 55.96 | 57.18 | 57.42 | 57.28 | 57.08 |
| Quarter | Shift | 89.26 | 89.22 | 89.14 | 88.42 | 88.91 |
| Split | Shift | 89.31 | 89.27 | 89.42 | 88.65 | 89.24 |
| Slow | Shift | 89.24 | 89.22 | 89.24 | 89.22 | 89.26 |

The worst immediate drop for Split was on the last visit. Food accuracy fell 11.72 points, then recovered to 55.47% after 2,000 shift ticks and 56.35% after 10,000. This explains why stopping immediately after replay gave a low score in vm-00256. The drop was visible only when including the fast component. Both residual decay and further gradient updates were active during recovery, so we cannot say which caused the rebound.

![The same held-out examples before, during and after the final replay visit](images/forecast.png)

### Did the same targets recover?

The [exploratory follow-up](../dev/recovery_targets.py) tracks individual food targets in Split’s final visit. Immediately after replay, Split lost 403 of the 1,146 targets it had predicted correctly and gained 163 others. Of those 403 losses, 152 were correct again at +500, 276 at +2,000 and 320 at +10,000. At +10,000 the total hit count reached 1,154, eight above the pre-visit score. **83 of the originally lost targets were still missed.** Each reading counts current hits, so a target can recover and then be lost again.

![Two examples showing a return and a persistent loss at visit 25](images/targets.png)

For this illustration we selected the first example in recording order with two initial hits, a loss after replay and two hits at +10,000. The second example is the first with two initial hits and a replay loss that is still missing at +10,000. These are examples of the two outcomes. The rates above use all 2,048 targets.

## Individual visits

Food accuracy in percent. Each row covers the same replay episodes and the same next 10,000 A ticks for the two predictors. The [interactive gallery](/home/user/data/research/visual-motor-agent/exp_00257/comparison.html) includes Slow and the letter readings.

| Visit | Quarter Before | Quarter After | Quarter +500 | Quarter +2k | Quarter +10k | Split Before | Split After | Split +500 | Split +2k | Split +10k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 56.93 | 59.52 | 59.67 | 59.52 | 59.67 | 56.98 | 54.79 | 56.59 | 58.06 | 58.74 |
| 2 | 59.38 | 61.08 | 61.13 | 60.89 | 61.43 | 57.86 | 54.49 | 58.06 | 58.94 | 59.18 |
| 3 | 60.84 | 60.11 | 60.06 | 60.55 | 60.06 | 59.28 | 56.30 | 57.08 | 60.06 | 59.52 |
| 4 | 60.50 | 60.16 | 60.25 | 60.25 | 60.11 | 59.86 | 52.98 | 56.79 | 59.81 | 60.16 |
| 5 | 60.40 | 59.13 | 59.67 | 59.42 | 60.01 | 60.01 | 55.57 | 58.20 | 59.96 | 60.60 |
| 6 | 60.11 | 61.52 | 61.38 | 61.67 | 61.43 | 60.16 | 56.10 | 57.76 | 60.21 | 59.91 |
| 7 | 61.28 | 60.30 | 59.72 | 60.40 | 59.96 | 59.52 | 53.12 | 54.59 | 59.52 | 59.81 |
| 8 | 60.94 | 61.23 | 61.23 | 61.23 | 61.33 | 59.08 | 51.90 | 55.37 | 59.18 | 59.03 |
| 9 | 61.52 | 60.55 | 60.55 | 60.45 | 60.64 | 59.18 | 53.52 | 57.03 | 58.94 | 59.96 |
| 10 | 59.81 | 59.23 | 58.94 | 59.28 | 58.69 | 57.86 | 51.76 | 55.03 | 57.67 | 58.06 |
| 11 | 58.59 | 58.89 | 59.13 | 59.18 | 59.42 | 57.62 | 55.27 | 57.67 | 58.11 | 58.40 |
| 12 | 58.89 | 58.94 | 58.94 | 58.98 | 58.94 | 57.47 | 54.25 | 56.45 | 58.50 | 58.79 |
| 13 | 58.59 | 58.54 | 58.98 | 58.89 | 58.59 | 58.35 | 48.88 | 52.73 | 57.23 | 58.06 |
| 14 | 57.81 | 59.47 | 59.81 | 59.96 | 59.47 | 57.37 | 53.56 | 55.52 | 58.20 | 58.89 |
| 15 | 58.74 | 58.79 | 58.01 | 58.30 | 58.15 | 58.11 | 50.54 | 53.27 | 57.62 | 57.67 |
| 16 | 58.35 | 59.62 | 59.57 | 59.86 | 60.25 | 56.59 | 51.27 | 53.32 | 57.81 | 57.67 |
| 17 | 60.50 | 58.98 | 58.74 | 58.94 | 58.94 | 57.32 | 51.42 | 53.96 | 56.98 | 56.84 |
| 18 | 58.79 | 57.81 | 58.15 | 58.25 | 58.84 | 56.79 | 46.53 | 51.56 | 56.35 | 56.69 |
| 19 | 58.30 | 59.67 | 59.96 | 59.96 | 59.72 | 55.76 | 54.93 | 55.81 | 58.54 | 58.01 |
| 20 | 58.64 | 58.79 | 58.98 | 58.50 | 59.03 | 56.64 | 50.44 | 54.05 | 56.64 | 56.35 |
| 21 | 58.54 | 59.33 | 59.72 | 59.86 | 60.06 | 56.88 | 48.29 | 51.90 | 56.49 | 57.42 |
| 22 | 59.91 | 59.18 | 58.84 | 59.13 | 58.89 | 56.35 | 51.22 | 54.59 | 57.03 | 57.47 |
| 23 | 58.40 | 58.25 | 58.45 | 58.74 | 59.08 | 57.28 | 52.29 | 54.93 | 56.30 | 57.13 |
| 24 | 57.28 | 59.96 | 59.33 | 59.42 | 59.03 | 56.05 | 49.12 | 52.69 | 56.54 | 56.79 |
| 25 | 59.52 | 58.89 | 59.03 | 59.08 | 58.74 | 55.96 | 44.24 | 51.07 | 55.47 | 56.35 |

## Method and limits

Both methods inherit the seed 1 [vm-00241 fork](../00241-discs/README.md) after 960,000 alternating ticks and 900,480 optimizer updates. One six-layer Transformer observes 24 grayscale 64 × 64 frames and predicts eight frames jointly. The [shared encoder and decoder](../00222-duration/README.md) stay frozen. Each complete window gives one update using pixel and latent mean squared errors, with no weight decay or world label. Each 500-tick episode gives 469 updates. In A, sixteen letters move one place right in reading order every seven ticks.

Quarter resumes vm-00254 after visit six with the full predictor, moments and optimizer clock. It takes 760,000 more A ticks and 19,000 replay ticks through visit 25, then 10,000 more A ticks. The two training methods use identical A episodes 1920–3919 and the same 50 old Discs episodes in the same order. Both follow-ups use A episodes 3920–3939. We reconstructed missing readings by restarting from the original pre-visit checkpoints, including both weight components where applicable. Those reconstructions never add updates to the main trajectories. We checked overlapping input hashes and both loss terms against the saved traces.

The four open recordings are 1001, 3001, 3002 and 3003. Food accuracy counts positive template matches within two pixels of the true position at +8 across 2,048 targets. A counts exact glyphs at +7 across 128 grids, seven display ages and 16 cells each, or 14,336 cells. Only the frozen history encodings are cached. The archives keep every scored image and all eight future frames of one example per age and world. The final exam stayed closed.

These visits share a training history and the same open examples. The results describe one training seed and one sequence of reminders. A first observed recovery time gives an upper bound on when the score first returned. We did not observe the intervals between checks.

## Reproduction

Use the project CPU and GPU Python environments and the original parent data on the RTX 4090. Run the following commands in this directory with a new output directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make restart verify
../dev/venv/bin/python -B ../dev/recovery_targets.py --out "$OUT" --dest "$OUT/targets"
```

The independent CPU audit rebuilds the schedules, checks saved states and overlapping losses, recomputes sampled training losses and forecasts, and recounts the scores. The GPU restart check covers both replay episodes and the first subsequent A episode at every visit for both methods. For a full training rerun and comparison against an existing output directory, use `make repeat`.

A clean export of `exp/vm-00257` matched the recorded source hashes and passed 268 tests. We reused the training trajectories and restarted all 50 visits through 500 ticks after replay. All 70,350 update loss pairs and the sampled weights matched exactly. The tagged code reproduced every archived forecast, score, chart, video and gallery, and passed the independent CPU audit.

## Next

Continue [quarter-rate training without replay](../00249-quarter/README.md) to the same million A ticks. This would measure how much the stored reminders add over the long run at that learning rate. A separate diagnostic could compare residual decay alone with continued training after the same visit.
