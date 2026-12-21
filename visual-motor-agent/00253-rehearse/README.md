# vm-00253 · Can occasional shift replay preserve three skills?

**Complete · 2026-12-21.** Source `exp/vm-00253` · [Plan](../tasks/00268-rehearse.md) · [Training](../dev/revisit_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/revisit_scores.py) · [Audit](../dev/revisit_check.py) · [Restart check](../dev/revisit_verify.py) · [Makefile](Makefile)

**One old shift update per sixteen new substitution updates helped the predictor recover the old rule. It still forgot it initially.** With quarter-rate AdamW, shift accuracy went from 88.09% to 6.62% after 500 ticks, then recovered to 69.13% at 96,000. Without reminders the same method ended at 6.54%. None of the three methods met the full retention requirement.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00253/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00253/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00253/images/accuracy.png) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00253/summary.json)

![Accuracy across the scheduled checkpoints](images/accuracy.png)

## Comparison

In [A](../00241-discs/README.md), sixteen letters shift one place to the right in reading order every seven ticks. In [D](../00240-substitution/README.md), each letter changes in place on the same schedule according to a fixed substitution. We paired histories with the same last grid. The two correct next grids differ on 13,349 of 14,336 cells. “Both” is the percentage of these disagreements where the predictor answers correctly for each history. A model using only the last frame cannot get both right.

The hypothesis was that occasional reminders of A could preserve both rules while the model learned D, without practicing Discs. We repeated [vm-00250](../00250-third-rule/README.md) on the RTX 3090. Practice used ordinary AdamW at 0.00003, Gentle used 0.0000075 and Split used fast and slow weights at 0.00003. The corresponding controls were Standard, Reduced and Dual.

Each predictor trained on the same 192 D episodes. For each block of 16 episodes, we chose one previously seen A episode without replacement, for twelve in all. We inserted one ordered A window before each group of 16 D updates. Each window belongs to one episode and rule. Training made 90,048 D updates plus 5,628 extra A updates. The controls had no extra updates.

The endpoint at 96,000 D ticks requires D ≥70% and Both ≥60%, with declines of at most five percentage points on A and ten on food from the original fork. We also checked the first scheduled measurement at or above 70% on D and stability across the last three readings.

## Results

| Training | First D ≥70% | D % | Both % | A % | Food % | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 500 | 89.02 | 0.47 | 6.45 | 19.34 | No |
| Practice | 500 | 88.80 | 65.53 | 67.84 | 25.68 | No |
| Reduced | 500 | 88.13 | 0.55 | 6.54 | 49.90 | No |
| Gentle | 500 | 88.40 | 66.06 | 69.13 | 51.66 | No |
| Dual | 500 | 88.04 | 0.43 | 6.47 | 51.95 | No |
| Split | 500 | 88.49 | 62.27 | 65.35 | 54.74 | No |

First crossing is in D ticks at scheduled measurements. The four accuracy columns use 96,000 D ticks.

All three replay methods learned D by the first scheduled reading and exceeded 60% joint accuracy at the endpoint. Gentle answered both histories correctly on 8,819 of 13,349 disagreements. Reduced without reminders scored 0.55% on the same test. This shows that the model could use the preceding frames to distinguish the two rules.

The allowed decline from 88.09% on A was five points. The smallest decline was 18.95 points for Gentle. Gentle and Split kept food within ten points of 55.91% without any Discs replay. Practice lost 30.22 points on food. These comparisons include the cost of the extra training updates.

## Learning and retention over time

| Training | D ticks | D % | Both % | A % | Food % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Practice | 0 | 6.80 | 0.20 | 88.09 | 55.91 |
| Practice | 500 | 88.00 | 0.75 | 6.61 | 54.15 |
| Practice | 3,000 | 89.29 | 0.82 | 6.54 | 54.10 |
| Practice | 12,000 | 88.85 | 2.98 | 9.03 | 54.10 |
| Practice | 24,000 | 88.44 | 5.87 | 11.68 | 51.12 |
| Practice | 48,000 | 88.57 | 58.61 | 61.52 | 43.41 |
| Practice | 72,000 | 88.76 | 66.36 | 68.89 | 34.08 |
| Practice | 96,000 | 88.80 | 65.53 | 67.84 | 25.68 |
| Gentle | 0 | 6.80 | 0.20 | 88.09 | 55.91 |
| Gentle | 500 | 78.75 | 0.48 | 6.62 | 55.22 |
| Gentle | 3,000 | 89.27 | 0.76 | 6.54 | 54.54 |
| Gentle | 12,000 | 89.04 | 2.94 | 8.57 | 53.96 |
| Gentle | 24,000 | 88.60 | 8.37 | 14.01 | 53.47 |
| Gentle | 48,000 | 87.90 | 62.73 | 65.65 | 52.88 |
| Gentle | 72,000 | 88.40 | 70.30 | 72.80 | 52.05 |
| Gentle | 96,000 | 88.40 | 66.06 | 69.13 | 51.66 |
| Split | 0 | 6.80 | 0.20 | 88.09 | 55.91 |
| Split | 500 | 87.92 | 0.79 | 6.67 | 54.44 |
| Split | 3,000 | 89.19 | 0.88 | 6.49 | 54.59 |
| Split | 12,000 | 88.70 | 4.97 | 11.14 | 55.13 |
| Split | 24,000 | 88.57 | 7.36 | 13.55 | 54.93 |
| Split | 48,000 | 88.30 | 59.93 | 63.36 | 54.15 |
| Split | 72,000 | 88.63 | 16.79 | 20.07 | 54.49 |
| Split | 96,000 | 88.49 | 62.27 | 65.35 | 54.74 |

For Gentle, joint accuracy rose from 8.37% at 24,000 D ticks to 62.73% at 48,000 and 70.30% at 72,000. It ended at 66.06%. Split retained the most food at the endpoint, yet its joint score went from 59.93% to 16.79% to 62.27% over the last three readings. In that middle reading, only 2,241 disagreements were correct for both histories, while the substitution score was still 88.63%. An endpoint alone hides this instability. These checkpoints cannot tell us how long the dip lasted or what caused it.

## Timing within each seven-tick display

This exploratory breakdown uses the saved +7 joint counts by display age. Age zero means the current grid appeared in the final observed frame. At ages one through six the model has seen that same grid for two through seven consecutive frames. Each column uses the same 1,907 disagreements.

| Predictor | D ticks | Age 0 | Age 1 | Age 2 | Age 3 | Age 4 | Age 5 | Age 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Practice | 96,000 | 3.51% | 62.98% | 83.95% | 81.23% | 83.48% | 79.71% | 63.82% |
| Gentle | 96,000 | 4.61% | 75.83% | 75.46% | 77.61% | 79.39% | 79.44% | 70.11% |
| Split | 48,000 | 4.67% | 68.17% | 66.91% | 71.05% | 70.95% | 68.96% | 68.80% |
| Split | 72,000 | 2.46% | 35.71% | 17.36% | 12.59% | 7.03% | 15.99% | 26.38% |
| Split | 96,000 | 5.24% | 71.21% | 77.66% | 70.01% | 69.48% | 73.31% | 68.96% |

At 96,000 ticks Gentle got both answers right for 88 of 1,907 disagreements on the first frame of a grid and 8,731 of 11,442 across the other six ages. All three methods struggled on that first frame. Split also dipped at every age at 72,000 ticks. The mix of ages is fixed across checkpoints, so a change in that mix cannot explain the dip.

## Reading the forecasts

![Examples from matched held-out histories and the corresponding predictions](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor alternated A and Discs for 960,000 ticks, or 900,480 updates, before the original fork. Its AdamW moments and clock carry over. A single six-layer Transformer takes 24 grayscale 64 × 64 frames and jointly predicts the next eight through the frozen [vm-00222 visual system](../00222-duration/README.md). Each complete 32-frame window gives one update on latent and pixel mean squared errors. Histories reset between episodes, giving 469 windows per 500 ticks. There is no weight decay or world label.

The slow weights start as a copy of the predictor at the original fork. AdamW updates the sum of fast and slow weights. The usual slow transfer moves toward the candidate with a half-life of 3,000 updates. The remaining fast residual decays with a half-life of 1,000 updates. The combined weights predict the next example.

We tested the four open recordings 1001, 3001, 3002 and 3003. Letter scores count exact predictions at +7 over 128 grids, seven ages and sixteen cells per grid. Clear correct letters also require pixel RMSE within 20% of ink-to-paper contrast. The denominator is all 14,336 cells. Ages on a grid are correlated. Food accuracy counts positive template matches within two pixels of the true center at +8 on 2,048 targets. Undetected means no positive match within eight pixels along each axis. All rows below use each predictor’s last checkpoint. This study has one training seed. The final exam stayed closed.

| Predictor | Clear A % | Clear D % | Food hits | Food undetected |
| --- | ---: | ---: | ---: | ---: |
| Practice | 62.29 | 86.36 | 526 | 209 |
| Gentle | 65.33 | 86.46 | 1058 | 22 |
| Split | 59.97 | 86.51 | 1121 | 23 |

## Reproduction

From this directory, use the project CPU and GPU Python environments and the archived parent outputs. Choose an empty output directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
```

The CPU audit checks the training schedule, saved state, sampled losses and forecasts, and score counts. The restart check below compares the recorded losses for the first episode after every nonterminal checkpoint. The check includes the A reminders inserted among those D windows. Use the same output and GPU.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
data="$HOME/data/research/visual-motor-agent"
for arm in Practice Gentle Split
do
    "$HOME/venvs/vm-gpu/bin/python" -Bu ../dev/revisit_verify.py --out "$OUT" --arm "$arm" \
        --vision "$data/exp_00222" --tape "$data/exp_00196/tapes/discs_s1/frames.npy" \
        --discs "$data/exp_00241" --dual-replay "$data/exp_00251"
done
```

A clean export of `exp/vm-00253` matched the recorded source and configuration hashes and passed all 241 tests. Verification reused the recorded trajectories. We checked the first episode after each nonterminal save. The two recorded loss terms matched exactly on every sampled update. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Compare one shift update per eight D updates with the current one per sixteen for Gentle and Split. Save more frequent readings, especially around the dip in Split, and repeat with another replay draw. Keep the D exposure fixed and report the extra updates.
