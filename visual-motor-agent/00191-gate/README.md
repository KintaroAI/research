# vm-00191 · Choosing when to use fast weights

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00205](../tasks/00205-gate.md) · [Makefile](Makefile) · [Selector](../dev/gate.py) · [Scoring](../dev/gate_eval.py)

**Comparing two predictions of the last eight observed frames recovered the original skill whenever the slow weights were frozen.** Across all 40,960 Decay choices, the selector always chose the slow weights on the original world and the combined weights on the new world. It received no world label. The result held in both orders, on both training seeds, at all five checkpoints. At 20k ticks it recovered the full pre-switch score of 84.90% for the Breakout ball or 34.23% for food.

**The constraint was learning the new skill.** When Breakout came second, choosing the combined weights gave 10.20% ball accuracy. Ordinary training reached 63.95%. When we allowed a small constant transfer into slow weights, the old skill faded even in the slow predictor. Choosing between the two could no longer recover it.

## At 20k ticks in the second world

All entries are percentages. Slow and Combined show the two fixed choices. Gate uses recent errors to choose between them. Ordinary is a separate training control. Scores are for positions 16 frames ahead. Combined use measures how often Gate selected Combined.

| First world | Split | Target | Slow | Combined | Gate | Ordinary | Combined use |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Breakout | Decay | Old ball | 84.90 | 0.00 | 84.90 | 0.00 | 0.00 |
| Breakout | Decay | New food | 0.00 | 4.15 | 4.15 | 7.25 | 100.00 |
| Breakout | Constant | Old ball | 0.00 | 0.00 | 0.00 | 0.00 | 71.09 |
| Breakout | Constant | New food | 1.42 | 5.10 | 4.98 | 7.25 | 98.68 |
| Discs | Decay | Old food | 34.23 | 0.10 | 34.23 | 0.00 | 0.00 |
| Discs | Decay | New ball | 0.00 | 10.20 | 10.20 | 63.95 | 100.00 |
| Discs | Constant | Old food | 0.46 | 0.07 | 0.46 | 0.00 | 0.00 |
| Discs | Constant | New ball | 3.12 | 29.45 | 23.41 | 63.95 | 74.71 |

## How the choice works

[vm-00190](../00190-fast-consolidation/README.md) trained the same video model on one world for 120k ticks and then the other for 20k more, without replaying the first world. Both split methods predicted with slow weights S plus fast changes F. The decay factor alone had a 1,000-update half-life. **Decay** kept S frozen at the switch. **Constant** transferred 0.0001 of the decayed fast changes into S each update. **Ordinary** used the original AdamW updates. We kept all these checkpoints fixed.

For a forecast starting just after frame s, the [selector](../dev/gate.py) does the following independently for each start.

1. Show both S and S + F the 24 real frames from s−31 through s−8. Have each predict the eight frames from s−7 through s.
2. Compare those predictions with the eight images already observed. Sum squared errors over all 64 × 64 pixels and eight frames. Choose the lower error. Exact ties go to S + F.
3. Use the selected predictor with the latest 24 real frames ending at s to forecast 100 frames. It generates eight frames per pass and continues on its own predicted codes. The choice stays fixed through +100.

This is a binary test of S + αF, with α equal to 0 or 1. The choice uses only observed grey images, with no world identity, object positions, reward or future frames. Computing the choice from scratch requires two additional eight-frame predictions for each start. We saved all decisions before joining them to the original forecasts. Each decision selects all objects, readings and horizons from the same trajectory. This lets us reuse the 100-frame forecasts in the earlier experiment without training or regenerating them all.

## How to read the results

We used both training orders and seeds 1 and 2 at 2k, 5k, 10k, 15k and 20k ticks after the switch. The open recordings were 1001 and 3001–3003 with 256 starts each. Recording 2001 stayed closed. The 81,920 choices reuse the same starts across checkpoints and predictors. Each percentage weights recordings equally. The combined-use percentage includes every start. A hit requires a detection within two pixels. Missing detections count as misses. Only fully visible active balls count. At +16 each seed has 1,010 eligible balls or 2,048 food targets.

The decision uses the **20k checkpoint at +16**. A lead requires at least three percentage points on both training seeds in at least three of the same four recordings. Reverse for a deficit. Unresolved differences cannot establish equivalence. We ask two questions for each order and split.

- **Does the selector use both skills?** It must beat Combined on the old task and Slow on the new task. It must also avoid a measured deficit to Slow on the old task and Combined on the new one.
- **Does the system improve on Ordinary?** It must beat Ordinary on the old task with no measured deficit on the new one.

| First world | Split | Uses both skills | Improves on Ordinary |
| --- | --- | --- | --- |
| Breakout | Decay | No | Pass |
| Breakout | Constant | No | No |
| Discs | Decay | Pass | No |
| Discs | Constant | No | No |

Each section shows gated accuracy by seed. Paired differences are percentage points at 20k. The five-save decision is a separate comparison using the average over all saves. Stable counts how many decisions stay the same when leaving out one save at a time. The final table gives percentages at each horizon. The remaining columns use +16. Centre is the alternate food position reader, Missing is the share without a detection and Other is accuracy for the paddle or poison. Whole-frame RMSE uses grey levels from 0 to 255.

## Breakout first, then Discs

With Decay, Gate recovered 1,715 of 2,020 eligible old balls at the endpoint, the same detections as Slow. Combined alone located none. Gate used Combined on all new food starts and reached 4.15%, versus zero for Slow and 7.25% for Ordinary.

This explains the two different decisions above. The gain on new food over Slow cleared three points on both seeds in only two recordings. In the other two, seed 1 located 15 of 512 targets within two pixels, or 2.93%. This misses the first test. The comparison against Ordinary passes because of the old-ball lead and an unresolved new-food deficit. The new food gaps were −3.76 and −2.44 points by seed. Gate scored below Ordinary on all eight seed and recording pairs. No recording showed a deficit of at least three points on both seeds. At +8 there was a measured deficit at 20k. The five-save +8 deficit survived only two of five omissions.

With Constant, Gate chose Slow on every old ball start at 2k, 5k and 10k. Its accuracy fell from 82.72% to 67.87% to 12.82% over those saves. By 20k both predictors scored zero. The apparent lead over Combined in the five-save average comes from those early saves.

![Breakout to Discs. Gating recovers the original ball score when the slow predictor stays fixed.](images/court_first.png)

### Accuracy at +16 by training seed

| Split | Target | Seed | 2k | 5k | 10k | 15k | 20k | Combined use at 20k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decay | Old ball | 1 | 81.68 | 81.68 | 81.68 | 81.68 | 81.68 | 0.00 |
| Decay | Old ball | 2 | 88.11 | 88.11 | 88.11 | 88.11 | 88.11 | 0.00 |
| Decay | New food | 1 | 1.03 | 1.32 | 2.10 | 3.47 | 3.66 | 100.00 |
| Decay | New food | 2 | 0.78 | 1.27 | 2.64 | 2.98 | 4.64 | 100.00 |
| Constant | Old ball | 1 | 80.89 | 73.86 | 17.52 | 0.00 | 0.00 | 43.55 |
| Constant | Old ball | 2 | 84.55 | 61.88 | 8.12 | 0.00 | 0.00 | 98.63 |
| Constant | New food | 1 | 0.98 | 1.42 | 2.78 | 4.15 | 4.83 | 99.22 |
| Constant | New food | 2 | 0.73 | 1.17 | 2.44 | 3.56 | 5.13 | 98.14 |

### Gate minus each fixed predictor at +16

| Split | Target | Reference | Seed 1 | Seed 2 | 20k | Five saves | Stable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decay | Old ball | Combined | +81.68 | +88.11 | ahead | ahead | 5/5 |
| Decay | Old ball | Slow | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Decay | Old ball | Ordinary | +81.68 | +88.11 | ahead | ahead | 5/5 |
| Decay | New food | Combined | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Decay | New food | Slow | +3.66 | +4.64 | unresolved | unresolved | 5/5 |
| Decay | New food | Ordinary | -3.76 | -2.44 | unresolved | unresolved | 5/5 |
| Constant | Old ball | Combined | +0.00 | +0.00 | unresolved | ahead | 5/5 |
| Constant | Old ball | Slow | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Constant | Old ball | Ordinary | +0.00 | +0.00 | unresolved | ahead | 5/5 |
| Constant | New food | Combined | -0.10 | -0.15 | unresolved | unresolved | 5/5 |
| Constant | New food | Slow | +3.56 | +3.56 | unresolved | unresolved | 5/5 |
| Constant | New food | Ordinary | -2.59 | -1.95 | unresolved | unresolved | 5/5 |

### Gated forecasts at 20k

| Split | Target | +8 | +16 | +32 | +64 | +100 | Centre | Missing | Other | Other missing | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decay | Old ball | 93.13 | 84.90 | 54.34 | 19.51 | 7.66 | — | 6.44 | 96.58 | 0.93 | 7.41 |
| Decay | New food | 27.56 | 4.15 | 0.34 | 0.10 | 0.27 | 3.88 | 39.21 | 5.98 | 28.12 | 27.65 |
| Constant | Old ball | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — | 100.00 | 0.00 | 100.00 | 24.89 |
| Constant | New food | 27.86 | 4.98 | 0.73 | 0.37 | 0.54 | 4.83 | 33.33 | 7.59 | 23.51 | 28.27 |

## Discs first, then Breakout

With Decay, Gate recovered 1,402 of 4,096 old food targets at 20k. Combined located four within two pixels. Gate also used Combined on every new ball start, gaining 10.20 points over Slow. This passes the test of using both skills. Both seeds trailed Ordinary on new balls by more than 50 points, so the comparison with Ordinary fails.

With Constant, Gate kept choosing Slow on every old food start, but accuracy fell from 34.55% at 2k to 0.46% at 20k. On new balls a separate problem appeared. Gate chose Combined on 1,530 of 2,048 starts at 20k. It scored 23.41% against 29.45% for always using Combined. This deficit held on both seeds at +16. A lower recent error over an entire image can select a predictor that does worse on the upcoming ball position.

![Discs to Breakout. Frozen slow weights retain food tracking. New ball accuracy remains below ordinary training.](images/discs_first.png)

### Accuracy at +16 by training seed

| Split | Target | Seed | 2k | 5k | 10k | 15k | 20k | Combined use at 20k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decay | Old food | 1 | 34.08 | 34.08 | 34.08 | 34.08 | 34.08 | 0.00 |
| Decay | Old food | 2 | 34.38 | 34.38 | 34.38 | 34.38 | 34.38 | 0.00 |
| Decay | New ball | 1 | 3.27 | 5.15 | 12.28 | 10.20 | 10.79 | 100.00 |
| Decay | New ball | 2 | 2.08 | 7.42 | 14.65 | 8.41 | 9.61 | 100.00 |
| Constant | Old food | 1 | 35.06 | 32.28 | 19.53 | 4.59 | 0.49 | 0.00 |
| Constant | Old food | 2 | 34.03 | 30.22 | 17.82 | 3.81 | 0.44 | 0.00 |
| Constant | New ball | 1 | 3.37 | 6.63 | 19.30 | 23.86 | 20.79 | 74.02 |
| Constant | New ball | 2 | 2.28 | 8.91 | 24.75 | 18.81 | 26.03 | 75.39 |

### Gate minus each fixed predictor at +16

| Split | Target | Reference | Seed 1 | Seed 2 | 20k | Five saves | Stable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decay | Old food | Combined | +33.94 | +34.33 | ahead | ahead | 5/5 |
| Decay | Old food | Slow | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Decay | Old food | Ordinary | +34.08 | +34.38 | ahead | ahead | 5/5 |
| Decay | New ball | Combined | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Decay | New ball | Slow | +10.79 | +9.61 | ahead | ahead | 5/5 |
| Decay | New ball | Ordinary | -52.86 | -54.64 | behind | behind | 5/5 |
| Constant | Old food | Combined | +0.34 | +0.44 | unresolved | ahead | 5/5 |
| Constant | Old food | Slow | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Constant | Old food | Ordinary | +0.49 | +0.44 | unresolved | ahead | 5/5 |
| Constant | New ball | Combined | -5.74 | -6.34 | behind | unresolved | 5/5 |
| Constant | New ball | Slow | +17.72 | +22.87 | ahead | ahead | 5/5 |
| Constant | New ball | Ordinary | -42.87 | -38.22 | behind | behind | 5/5 |

### Gated forecasts at 20k

| Split | Target | +8 | +16 | +32 | +64 | +100 | Centre | Missing | Other | Other missing | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decay | Old food | 75.98 | 34.23 | 5.62 | 0.66 | 0.66 | 34.72 | 3.27 | 53.59 | 2.00 | 21.30 |
| Decay | New ball | 21.00 | 10.20 | 3.73 | 0.50 | 0.40 | — | 76.93 | 88.87 | 1.66 | 9.33 |
| Constant | Old food | 8.28 | 0.46 | 0.00 | 0.02 | 0.00 | 0.37 | 93.12 | 0.95 | 75.22 | 33.08 |
| Constant | New ball | 37.64 | 23.41 | 9.05 | 2.16 | 1.10 | — | 58.71 | 92.63 | 1.56 | 9.10 |

## Limits and next test

These worlds look very different. Each forecast and its entire history come from one world. No example crosses a live transition. A rule that separates these worlds may fail when appearances overlap or physics changes behind a similar image. The selector has no trained memory of its own. This experiment tests access to existing knowledge. It does not test whether the model can consolidate a useful new skill into lasting weights.

The next comparison can use the archived switch and Ordinary checkpoints. Keep the old predictor frozen, allow the other predictor to learn without fast decay and apply exactly the same eight-frame choice. This would test whether we can keep the old score while closing the new-task gap. Treat it as a two-model baseline with the storage and inference costs of two predictors. It would still leave open how to handle a third world or a gradual transition.

## Checks

We verified the 1,585-file vm-00190 manifest before calculating choices. Four CPU workers processed the two training orders and two seeds in 4 minutes 11 seconds including the input check. No training runs were needed. Each of the 320 records holds 256 paired errors. There were no ties. A [second implementation](../dev/gate_check.py) reconstructed the choices from the errors and recounted all results using the 672 original records. It verified 108 paired comparisons, their endpoints, all 540 checkpoint omissions and both decision rules.

The [direct replay](../dev/gate_replay.py) reproduced four records covering both orders, both splits and all four open recording seeds. It generated the choices and forecast pixels from history before reading the archived decisions or scores. Each of these four records happened to select the same predictor for every start. We added a fifth verification on new balls with Discs first, Constant, seed 1 at 20k on recording 1001. This one used Combined on 194 of 256 starts and Slow on 62. All 1,280 repeated starts matched the saved errors, choices, detections and pixel error readings. We checked the other 315 records from stored errors and readings without repeating inference.

## Reproduction

Use the project CPU environment and a fresh absolute output directory. The [Makefile](Makefile) defaults to `~/data/research/visual-motor-agent` for the archive root. `PREVIOUS` points to `exp_00190` with its checkpoints, metadata and original exam files. `MIXED` points to `exp_00170` for the open recording fingerprints and eligibility masks. The `inputs` target checks the original archive's `SHA256RESULT` manifest. If rebuilding the earlier experiment from scratch, verify that run with its own checks first.

From `visual-motor-agent/00191-gate` with the original archives in place, run

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00191"
make test
make inputs
make -j4 choices
make tables
make check
make media
cd ../dev
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  ./venv/bin/python -Bu gate_replay.py --out "$OUT"
```

The optional final command repeats four records from pixels. To check the mixed choices too, call `gate_replay.repeat(out, previous, marks, "Discs", "Constant", 1, 20000, "court", "work")` with the same paths and recording fingerprints. For alternate data roots, pass the same `--previous` and `--mixed` directories used with Make. Use a new output directory if changing models or the selector. Each worker can resume completed choices from the same inputs.

The archive is `~/data/research/visual-motor-agent/exp_00191/`. It holds the two errors and decision for each start in `choices/`, [scores](../dev/gate_eval.py) in `worlds.npz`, `tables.md` and `decisions.json`, and frozen code under `src/`. The [media script](../dev/gate_media.py) writes charts to `images/` and four 48-second clips to `videos/`. In `court_first_court.mp4`, `court_first_discs.mp4`, `discs_first_discs.mp4` and `discs_first_court.mp4`, the first word denotes the world learned first and the last word denotes the recording shown. The clips use four fixed starts on recording 3001, both training seeds and the 20k checkpoint. The column label shows which predictor the gate used after all 32 observations.
