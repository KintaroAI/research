# vm-00216 · Do longer lives help the Transformer bank?

**Complete · 2026-12-20.** Source `exp/vm-00216` · [Task 00231](../tasks/00231-long-bank.md) · [Continuation](../dev/long_bank.py) · [Model](../dev/twenty_model.py) · [Scoring](../dev/twenty_eval.py) · [Tables](../dev/router_tables.py) · [Audit](../dev/long_check.py) · [Videos](../dev/router_media.py) · [Makefile](Makefile)

**Longer training did not improve the learned router on unseen combinations.** Its two-seed average fell from 15.37% to 15.09% at +16. The fixed input gate went from 16.47% to 16.96%, and Solo from 14.14% to 15.46%. None gained two percentage points in both seeds. This is a pilot.

The learned gate still selected two Transformers, but by 480k the stronger vote averaged **99.8% and 99.9%** of the mixture in the two seeds. That is close to using a single winner per forecast block. The identity of that winner could still change. The fixed gate kept the stronger share around 56–57%.

## Comparing the same lives at 60k and 480k

Unseen accuracy measures individual squares painted with the correct shade within two pixels of their true center 16 frames into the future. Each period averages six matched checkpoints. We asked for two percentage points of improvement in both seeds. We also omitted each pair of checkpoints in turn to show how much individual saves influenced the difference.

Learned trains a gate to pick two of 20 full Transformers and balance their use. Fixed holds its randomly initialized gate constant while training the selected Transformers. Solo trains one Transformer. Local is the earlier [local correction model](../00212-latest/README.md). Dense is the starting predictor with all weights fixed.

| Seed and arm | 35k–60k (%) | 455k–480k (%) | Change (pp) | Omit one pair (pp) |
|---|---:|---:|---:|---:|
| 1 · Learned | 15.97 | 16.47 | 0.50 | -0.00 to 0.84 |
| 1 · Fixed | 16.65 | 17.73 | 1.08 | 0.80 to 1.45 |
| 1 · Solo | 14.62 | 16.66 | 2.05 | 1.57 to 2.55 |
| 1 · Local | 16.65 | 14.11 | -2.54 | -2.73 to -2.13 |
| 1 · Dense | 16.39 | 16.39 | 0.00 | — |
| 2 · Learned | 14.76 | 13.71 | -1.06 | -1.31 to -0.56 |
| 2 · Fixed | 16.29 | 16.20 | -0.09 | -0.35 to 0.09 |
| 2 · Solo | 13.66 | 14.26 | 0.59 | 0.23 to 0.95 |
| 2 · Local | 16.16 | 14.10 | -2.06 | -2.32 to -1.60 |
| 2 · Dense | 15.21 | 15.21 | 0.00 | — |

Unseen +16 accuracy in percent at the intermediate and individual late checkpoints.

| Seed and arm | 120k | 240k | 360k | 455k | 460k | 465k | 470k | 475k | 480k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Learned | 12.67 | 16.44 | 16.99 | 16.78 | 18.21 | 15.95 | 15.71 | 16.88 | 15.30 |
| 1 · Fixed | 14.62 | 16.35 | 18.63 | 19.04 | 18.59 | 16.88 | 18.06 | 17.32 | 16.48 |
| 1 · Solo | 13.28 | 17.07 | 16.99 | 16.85 | 18.19 | 16.24 | 16.90 | 16.48 | 15.32 |
| 1 · Local | 12.86 | 14.31 | 14.88 | 14.97 | 15.16 | 12.56 | 13.36 | 14.51 | 14.09 |
| 2 · Learned | 12.30 | 13.83 | 14.01 | 15.10 | 13.79 | 12.95 | 11.04 | 14.05 | 15.32 |
| 2 · Fixed | 14.69 | 15.61 | 15.37 | 17.19 | 15.81 | 15.54 | 15.87 | 16.48 | 16.29 |
| 2 · Solo | 13.88 | 13.90 | 14.53 | 15.30 | 14.77 | 13.63 | 11.85 | 14.36 | 15.63 |
| 2 · Local | 15.52 | 14.07 | 14.47 | 15.91 | 11.94 | 14.79 | 12.03 | 14.38 | 15.56 |

Paired differences in percentage points on the six late checkpoints. The same two-point threshold applies to a lead over a reference.

| Seed and comparison | Mean (pp) | Omit one save (pp) |
|---|---:|---:|
| 1 · Learned − Solo | -0.19 | -0.31 to 0.01 |
| 1 · Learned − Fixed | -1.25 | -1.43 to -1.04 |
| 1 · Learned − Local | 2.36 | 2.16 to 2.60 |
| 1 · Learned − Dense | 0.08 | -0.27 to 0.32 |
| 1 · Fixed − Solo | 1.06 | 0.84 to 1.20 |
| 1 · Fixed − Local | 3.62 | 3.40 to 3.87 |
| 1 · Fixed − Dense | 1.34 | 1.07 to 1.59 |
| 2 · Learned − Solo | -0.55 | -0.62 to -0.46 |
| 2 · Learned − Fixed | -2.49 | -2.79 to -2.02 |
| 2 · Learned − Local | -0.40 | -0.84 to -0.11 |
| 2 · Learned − Dense | -1.50 | -1.83 to -0.97 |
| 2 · Fixed − Solo | 1.94 | 1.52 to 2.20 |
| 2 · Fixed − Local | 2.09 | 1.74 to 2.37 |
| 2 · Fixed − Dense | 0.98 | 0.79 to 1.12 |

Fixed led Learned at all 12 late seed-by-checkpoint comparisons. The mean margins were 1.25 and 2.49 points. It also led Solo and Dense in each seed. Only the lead over Local cleared two points in both seeds. Learned improved by 0.50 points in seed 1 and lost 1.06 in seed 2. Solo had the largest average improvement, even though it had the lowest initial score of the three continued arms.

## Watching choices over time

- [Moving squares](/home/user/data/research/visual-motor-agent/exp_00216/videos/shades.mp4) changes the relation between shades and motion.
- [Breakout and Discs](/home/user/data/research/visual-motor-agent/exp_00216/videos/switch.mp4) alternates two unfamiliar worlds.
- [Nine forecasts](/home/user/data/research/visual-motor-agent/exp_00216/videos/forecast.mp4) compares both banks and Solo with the recorded future.

![Each pair of lit squares shows the two predictors active on this observation](images/switch.png)

Seed 1 at 480k. We compared the same 500-frame streams at 60k and 480k. Each lamp shows the ID of a predictor selected for the next eight frames after 24 frames of real context. A change requires at least one new ID. Within each of the four visits we counted 101 comparisons whose two histories both fit within the visit. The first 24 comparisons after each cut are transitions.

| Stream and gate | Within 60k | Within 480k | Transition 60k | Transition 480k |
|---|---:|---:|---:|---:|
| Moving squares · Learned | 64 of 404 (15.8%) | 39 of 404 (9.7%) | 12 of 72 (16.7%) | 6 of 72 (8.3%) |
| Moving squares · Fixed | 156 of 404 (38.6%) | 156 of 404 (38.6%) | 35 of 72 (48.6%) | 35 of 72 (48.6%) |
| Breakout and Discs · Learned | 78 of 404 (19.3%) | 46 of 404 (11.4%) | 23 of 72 (31.9%) | 28 of 72 (38.9%) |
| Breakout and Discs · Fixed | 136 of 404 (33.7%) | 136 of 404 (33.7%) | 43 of 72 (59.7%) | 43 of 72 (59.7%) |

## Who contributes?

![Selection frequencies for the private predictors](images/usage.png)

Effective count is the exponential of selection entropy. Peak is the busiest predictor's share of both selection slots. Top weight measures the stronger vote in an average prediction. We include all four blocks in the 480k forecast reading.

| Seed and gate | Trained IDs | All training | Last 25k | Forecast | Forecast peak (%) | Top weight (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Learned | 20 | 9.98 | 6.89 | 6.64 | 50.00 | 99.82 |
| 1 · Fixed | 20 | 17.53 | 17.37 | 17.34 | 13.40 | 56.84 |
| 2 · Learned | 20 | 10.55 | 7.49 | 7.53 | 49.95 | 99.88 |
| 2 · Fixed | 20 | 18.54 | 18.37 | 18.54 | 9.87 | 56.42 |

At 480k we transferred each ranked four-block schedule to a different starting point in the same recording and assignment. The receiving start keeps its own mixing weights. We averaged the four reassignments and asked for a two-point lead over them in both seeds. Each forecast follows its own predicted trajectory.

| Seed and gate | Normal +16 (%) | Reassigned +16 (%) | Normal − reassigned (pp) | Pairs changed (%) |
|---|---:|---:|---:|---:|
| 1 · Learned | 15.30 | 15.41 | -0.12 | 87.98 |
| 1 · Fixed | 16.48 | 16.78 | -0.30 | 99.03 |
| 2 · Learned | 15.32 | 15.34 | -0.02 | 91.24 |
| 2 · Fixed | 16.29 | 15.37 | 0.92 | 99.14 |

For Learned the average stronger vote at 60k had been 80.3% and 84.9%. The effective number of selected IDs across forecasts fell from 14.5 and 16.0 at 60k to 6.6 and 7.5 at 480k. On the moving-squares stream the pair changed on only 9.7% of ordinary steps at 480k. Reassigning the schedules changed most pairs with almost no effect on Learned’s score. Fixed scored slightly worse with its original schedule in one seed and better in the other. The comparison cannot tell whether the more even mixture explains Fixed’s lead.

### Is it always the same Transformer?

A follow-up count across all 12,288 saved block decisions per seed at 480k shows just how concentrated the votes became. In seed 1, ID **12** was in every pair and led 12,215 times. It received 99.40% of all mixing weight. In seed 2, ID **2** appeared 12,276 times and led 12,252 times. It received 99.66% of all weight. So a change in the lit squares can have little effect on the output. These are learned preferences on the open recordings. Neither ID is wired into the architecture.

Recount the dominant ID, appearances, first-place count and share of total weight from the result directory with the following snippet.

```python
import numpy as np
for seed in (1, 2):
    with np.load(f"Twenty_s{seed}/routes_480000.npz") as f:
        ids = f["ids"].reshape(-1, 2)
        weights = f["gains"].reshape(-1, 2)
    total = np.bincount(ids.ravel(), weights=weights.ravel(), minlength=20)
    j = total.argmax()
    print(j, (ids == j).sum(), (ids[:, 0] == j).sum(), total[j] / total.sum())
```

## Quality across horizons

![The first held-out example with selected IDs and forecast outcomes](images/forecast.png)

Late means in percent. The first assignment ends at 20k. Two current assignments then alternate every 500 ticks. The other three assignments recombine known shades and motion laws. The joint measure requires all three targets to be eligible and correct.

| First (%) | +8 | +16 | +32 | Joint +16 |
|---|---:|---:|---:|---:|
| 1 · Learned | 50.38 | 13.04 | 2.37 | 0.17 |
| 1 · Fixed | 54.62 | 14.41 | 2.52 | 0.57 |
| 1 · Solo | 50.88 | 13.05 | 2.29 | 0.13 |
| 1 · Local | 50.58 | 13.11 | 2.07 | 0.10 |
| 1 · Dense | 52.79 | 14.33 | 2.70 | 0.00 |
| 2 · Learned | 54.98 | 11.85 | 1.82 | 0.07 |
| 2 · Fixed | 58.58 | 13.80 | 1.76 | 0.20 |
| 2 · Solo | 55.81 | 12.12 | 1.78 | 0.07 |
| 2 · Local | 56.65 | 12.56 | 1.87 | 0.30 |
| 2 · Dense | 56.52 | 14.40 | 1.64 | 0.00 |

| Current (%) | +8 | +16 | +32 | Joint +16 |
|---|---:|---:|---:|---:|
| 1 · Learned | 57.19 | 17.80 | 3.27 | 0.70 |
| 1 · Fixed | 57.44 | 19.32 | 3.74 | 0.91 |
| 1 · Solo | 57.76 | 18.62 | 3.34 | 0.64 |
| 1 · Local | 50.55 | 14.13 | 1.89 | 0.15 |
| 1 · Dense | 53.83 | 16.54 | 2.70 | 0.20 |
| 2 · Learned | 55.76 | 14.40 | 2.26 | 0.24 |
| 2 · Fixed | 59.33 | 16.73 | 2.63 | 0.42 |
| 2 · Solo | 56.73 | 14.83 | 2.50 | 0.19 |
| 2 · Local | 55.16 | 14.07 | 1.89 | 0.69 |
| 2 · Dense | 55.67 | 15.39 | 2.30 | 0.51 |

| Unseen (%) | +8 | +16 | +32 | Joint +16 |
|---|---:|---:|---:|---:|
| 1 · Learned | 55.27 | 16.47 | 2.91 | 0.40 |
| 1 · Fixed | 56.77 | 17.73 | 3.16 | 0.67 |
| 1 · Solo | 55.81 | 16.66 | 3.05 | 0.40 |
| 1 · Local | 50.41 | 14.11 | 2.13 | 0.17 |
| 1 · Dense | 53.81 | 16.39 | 2.87 | 0.34 |
| 2 · Learned | 55.62 | 13.71 | 2.14 | 0.22 |
| 2 · Fixed | 59.14 | 16.20 | 2.37 | 0.49 |
| 2 · Solo | 56.24 | 14.26 | 2.24 | 0.30 |
| 2 · Local | 55.60 | 14.10 | 1.80 | 0.54 |
| 2 · Dense | 55.85 | 15.21 | 1.95 | 0.54 |

## Retention of the first assignment

We required acquisition of two points over Dense at 20k and no more than two lost since then in either period in both seeds. The last columns track the original hits on targets Dense missed.

| Seed and arm | 20k (%) | 20k − Dense (pp) | Early change (pp) | Late change (pp) | Kept at 60k | Kept at 480k |
|---|---:|---:|---:|---:|---:|---:|
| 1 · Learned | 16.17 | 1.84 | -1.13 | -3.14 | 35 of 108 | 21 of 108 |
| 1 · Fixed | 16.11 | 1.78 | -0.45 | -1.70 | 41 of 101 | 23 of 101 |
| 1 · Solo | 14.26 | -0.07 | -0.75 | -1.21 | 34 of 115 | 26 of 115 |
| 1 · Local | 15.84 | 1.51 | -0.70 | -2.73 | 24 of 54 | 21 of 54 |
| 2 · Learned | 13.94 | -0.46 | 0.34 | -2.09 | 36 of 106 | 19 of 106 |
| 2 · Fixed | 15.98 | 1.58 | -0.10 | -2.18 | 59 of 115 | 38 of 115 |
| 2 · Solo | 14.20 | -0.20 | -0.99 | -2.08 | 48 of 118 | 28 of 118 |
| 2 · Local | 15.12 | 0.72 | -0.32 | -2.56 | 37 of 74 | 34 of 74 |

No arm acquired the required lead on the first assignment. Learned lost more than two points from 20k to the late mean in both seeds. Of the early successes on targets Dense missed, it still got 21 of 108 and 19 of 106 right at 480k. New hits partially replaced those losses. An average score alone would obscure this turnover.

## Method and reproduction

We restored each 60k predictor, private AdamW moments and update count from [vm-00214](../00214-twenty/README.md) or [vm-00215](../00215-random/README.md), including the gate, optimizer and running load when applicable. Both banks use two out of 20 independent Transformers. The frozen encoder turns 24 frames into six latent grids. Each winner sees the full history. We mix their predictions of change with the gate's softmax weights, add the result to the latest state and decode eight frames with a frozen decoder. There is no always-active Transformer.

Only the winners learn from their latest 32-frame window. Loss combines latent and pixel mean squared error. Learned also has a load penalty. There is one update per eligible tick at learning rate 0.00003, without sampled replay. The continuation adds 840 episodes of 500 ticks and 393,960 updates to the original 120 episodes and 56,280 updates. The first 60k repeat Dense's original footage. We used the exact extended training sequence from vm-00212.

We turned off learning for every evaluation. Four predicted blocks feed back their own encoded trajectory. On each of 128 starts per recording and assignment, we apply the [pixel detector](../dev/composite_score.py). At least half the target must be visible and missed detections count as misses. Recordings 1001 and 3001–3003, assignments within each group, and saves within each period have equal weight. We left the final exam closed.

Use the original data archives and a fresh output directory. Both seeds ran alongside the random-pair control. PCI cards 0 and 1 trained seeds 1 and 2 on the RTX 3090 and 4090. The 4090 scored predictions.

```bash
export DATA="$HOME/data/research/visual-motor-agent"
export OUT="$(mktemp -d)"
make regression
make -j2 parity
make -j2 run
make score
make tables
make check
make media
make verify
```

An initial resume test on the 3090 failed during CUDA graph capture before training. We switched the reference path of the test to eager execution and retained graph capture on the resumed path. The original 4090 test had already passed. Only the parity fixture changed. The original source, diff and hashes are archived with the results.

The CPU audit rebuilt the optimizer state from each of the six saved prefixes, checked the next predicted choices and recounted 70 new and 92 archived forecasts. It checked restored tensors and selected IDs exactly, allowing small CPU and GPU differences on the first resumed mixing weights and losses. A separate check decoded the three videos and matched the IDs, weights and forecast panels to their sources. Full outputs are in `~/data/research/visual-motor-agent/exp_00216/`.

A clean export of `exp/vm-00216` matched the recorded source and configuration hashes, passed all 261 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings, continuous choices and movie sources. The summary, three figures and three videos matched byte for byte. The six continuations were not repeated.

## Next

Task 00232 compares the two input gates with two random predictors chosen every sixteen ticks. That comparison asks how far we get with equal weights and no access to the image during selection.
