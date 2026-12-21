# vm-00255 · Can persistent errors regulate slow learning?

**Complete · 2026-12-21.** Source `exp/vm-00255` · [Plan](../tasks/00270-adaptive.md) · [Training](../dev/revisit_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/revisit_scores.py) · [Audit](../dev/revisit_check.py) · [Restart check](../dev/revisit_verify.py) · [Makefile](Makefile)

**The transfer rule reacted to the new task in the first episode, but the model still lost the original letter shift.** The slow transfer fraction averaged 2.19 times its usual value during the first substitution episode and 0.52 times during the first familiar episode. Food accuracy improved by 1.66 and 0.88 percentage points over fixed transfer, below the planned five-point improvement in both tests.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00255/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00255/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00255/images/accuracy.png) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00255/summary.json)

![Accuracy across the scheduled checkpoints](images/accuracy.png)

## Comparison

In [A](../00241-discs/README.md), sixteen letters shift one place to the right in reading order every seven ticks. In [D](../00240-substitution/README.md), each letter changes in place on the same schedule according to a fixed substitution. We paired histories with the same last grid. The two correct next grids differ on 13,349 of 14,336 cells. “Both” is the percentage of these disagreements where the predictor answers correctly for each history. A model using only the last frame cannot get both right.

Can a sustained rise in prediction error selectively accelerate slow learning? We used the [vm-00247](../00247-consolidate/README.md) fast and slow predictor with one change to the slow transfer. SurpriseD saw 96,000 ticks of new substitutions, matching [Dual](../00250-third-rule/README.md) on the RTX 3090. SurpriseA saw 240,000 familiar shift ticks, matching Live. Both adaptive runs used the RTX 3090. Live used the RTX 4090. All used AdamW at 0.00003 without replay.

Before each update we add the latent and pixel errors in float64. The baseline starts at the mean over the 40 episodes preceding the fork. Persistence starts at zero. We divide error by the previous baseline plus 1e−12, subtract one and clamp the result to [0, 1]. Persistence tracks that excess with a 32-update half-life. The baseline tracks error with a 4,096-update half-life. We multiply the usual slow transfer fraction by 0.25 + 3.75 × updated persistence. The residual decay is unchanged. No evaluation scores, labels or rewards enter this rule.

At the endpoint we require declines from the fork of at most five percentage points on A and ten on food. On D we additionally require D ≥70% and Both ≥60% and check whether D reached 70% at 500 ticks. A separate improvement test requires five more food points than the corresponding fixed control, with at most five lost on each tested letter rule.

## Results

| Training | Ticks | D % | Both % | A % | Food % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dual | 96000 | 88.04 | 0.43 | 6.47 | 51.95 |
| SurpriseD | 96000 | 88.34 | 0.45 | 6.42 | 53.61 |
| Live | 240000 | — | — | 87.63 | 54.25 |
| SurpriseA | 240000 | — | — | 87.60 | 55.13 |

SurpriseD reached 88.25% on substitutions by 500 ticks, clearing the 70% requirement at the first check. By then the old shift had already fallen from 88.09% to 6.42%. At the end, food was only 2.29 points below its starting 55.91%, but joint accuracy was 0.45% and the shift still scored 6.42%. This failed the three-skill test.

SurpriseA passed the familiar-task test. The shift lost 0.48 points and food lost 0.78 points from the fork. Across the two runs the adaptive rule gained 34 and 18 food hits over the respective controls, short of the improvement criterion. Differences are calculated before rounding.

## How much the rule changed slow learning

| Training | First 32 | First episode | Mean | Last episode | Minimum | Maximum | Updates above 1× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SurpriseD | 1.3241 | 2.1918 | 0.7756 | 0.7758 | 0.3304 | 3.5783 | 714 of 90,048 |
| SurpriseA | 0.5156 | 0.5214 | 0.8329 | 0.8683 | 0.2500 | 1.4626 | 35,621 of 225,120 |

Each value except the last column is a multiplier of the fixed slow transfer fraction. The first and last episodes each contain 469 updates.

## Checkpoints

| Training | Ticks | D % | Both % | A % | Food % | Fixed food % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SurpriseD | 0 | 6.80 | 0.20 | 88.09 | 55.91 | 55.91 |
| SurpriseD | 500 | 88.25 | 0.52 | 6.42 | 56.05 | 56.10 |
| SurpriseD | 3,000 | 88.90 | 0.50 | 6.49 | 56.15 | 56.45 |
| SurpriseD | 12,000 | 89.24 | 0.49 | 6.44 | 55.71 | 55.96 |
| SurpriseD | 24,000 | 88.50 | 0.47 | 6.49 | 55.76 | 55.76 |
| SurpriseD | 48,000 | 88.04 | 0.44 | 6.40 | 55.37 | 55.13 |
| SurpriseD | 72,000 | 88.11 | 0.40 | 6.40 | 54.64 | 54.10 |
| SurpriseD | 96,000 | 88.34 | 0.45 | 6.42 | 53.61 | 51.95 |
| SurpriseA | 0 | — | — | 88.09 | 55.91 | 55.91 |
| SurpriseA | 3,000 | — | — | 87.49 | 56.25 | 56.40 |
| SurpriseA | 12,000 | — | — | 87.33 | 56.64 | 56.59 |
| SurpriseA | 48,000 | — | — | 87.43 | 56.88 | 56.93 |
| SurpriseA | 96,000 | — | — | 87.21 | 56.10 | 55.71 |
| SurpriseA | 144,000 | — | — | 87.44 | 56.54 | 56.64 |
| SurpriseA | 192,000 | — | — | 88.13 | 55.96 | 55.62 |
| SurpriseA | 240,000 | — | — | 87.60 | 55.13 | 54.25 |

In the first episode the rule separated the new task from the familiar one in the expected direction. Across the full runs it accelerated transfer above the fixed rate on only 0.79% of substitution updates and 15.82% of familiar shift updates. Mean transfer was lower on substitutions. Relative prediction error can rise during a familiar task, so the multiplier is a poor indicator of which task is new over these full sequences.

Both mean multipliers were below one. Without fixed controls matched to these lower average rates we cannot attribute the small food gains to the timing of the changes. The hardware difference on the familiar task adds uncertainty. These results cover one choice of baseline and time constants.

## Reading the forecasts

![Examples from matched held-out histories and the corresponding predictions](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor alternated A and Discs for 960,000 ticks, or 900,480 updates, before the original fork. Its AdamW moments and clock carry over. A single six-layer Transformer takes 24 grayscale 64 × 64 frames and jointly predicts the next eight through the frozen [vm-00222 visual system](../00222-duration/README.md). Each complete 32-frame window gives one update on latent and pixel mean squared errors. Histories reset between episodes, giving 469 windows per 500 ticks. There is no weight decay or world label.

The slow weights start as a copy of the predictor at the original fork. AdamW updates the sum of fast and slow weights. The usual slow transfer moves toward the candidate with a half-life of 3,000 updates. The remaining fast residual decays with a half-life of 1,000 updates. The combined weights predict the next example.

We tested the four open recordings 1001, 3001, 3002 and 3003. Letter scores count exact predictions at +7 over 128 grids, seven ages and sixteen cells per grid. Clear correct letters also require pixel RMSE within 20% of ink-to-paper contrast. The denominator is all 14,336 cells. Ages on a grid are correlated. Food accuracy counts positive template matches within two pixels of the true center at +8 on 2,048 targets. Undetected means no positive match within eight pixels along each axis. All rows below use each predictor’s last checkpoint. This study has one training seed. The final exam stayed closed.

| Predictor | Clear A % | Clear D % | Food hits | Food undetected |
| --- | ---: | ---: | ---: | ---: |
| SurpriseD | 5.80 | 86.34 | 1098 | 16 |
| SurpriseA | 86.32 | — | 1129 | 14 |

## Reproduction

From this directory, use the project CPU and GPU Python environments and the archived parent outputs. Choose an empty output directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
```

The CPU audit checks the training schedule, saved state, sampled losses and forecasts, and score counts. The restart check below compares the recorded losses for the first episode after every nonterminal checkpoint. It also checks the adaptive state after each sampled update. Use the same output and GPU.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
data="$HOME/data/research/visual-motor-agent"
for arm in SurpriseD SurpriseA
do
    "$HOME/venvs/vm-gpu/bin/python" -Bu ../dev/revisit_verify.py --out "$OUT" --arm "$arm" \
        --vision "$data/exp_00222" --tape "$data/exp_00196/tapes/discs_s1/frames.npy" \
        --discs "$data/exp_00241" --dual-replay "$data/exp_00251"
done
```

A clean export of `exp/vm-00255` matched the recorded source and configuration hashes and passed all 241 tests. Verification reused the recorded trajectories. We checked the first episode after each nonterminal save. The two recorded loss terms and adaptive transfer state matched exactly on every sampled update. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

If testing the rule further, compare adaptive transfer to a fixed multiplier near 0.8 on the same GPU, using identical data and measuring both rules in the first 500 ticks.
