# vm-00254 · Can quarter-rate training benefit from stored replay?

**Complete · 2026-12-21.** Source `exp/vm-00254` · [Plan](../tasks/00269-quarter-replay.md) · [Training](../dev/revisit_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/revisit_scores.py) · [Audit](../dev/revisit_check.py) · [Restart check](../dev/revisit_verify.py) · [Makefile](Makefile)

**With the same replay schedule, quarter-rate AdamW and fast and slow weights were one food hit apart before the sixth visit.** They scored 60.11% and 60.16%, respectively. Quarter-rate training without replay scored 54.35%. The two replay methods responded differently to the last visit.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00254/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00254/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00254/images/accuracy.png) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00254/summary.json)

![Accuracy across the scheduled checkpoints](images/accuracy.png)

## Comparison

Can ordinary AdamW with a lower learning rate and the same replay budget preserve the old motion skill as well as fast and slow weights? SmallReplay used 0.0000075 on the RTX 4090. It saw the same 480 new A episodes and the same twelve stored Discs episodes as [Replay](../00246-replay/README.md) and [DualReplay](../00251-dual-replay/README.md), both at 0.00003. Replay used ordinary AdamW. DualReplay used fast and slow weights. [Quarter](../00249-quarter/README.md) trained at 0.0000075 on the same A sequence alone.

After every 40,000 ticks of A we replayed two 500-tick Discs episodes from the original training sequence. This adds 5,628 updates, for 230,748 total over 246,000 ticks. The six readings below precede those visits. The first precedes any replay. The final column shows the immediate effect of visit six.

Protection requires the lowest pre-visit food score to stay within ten percentage points of the starting score and the lowest measured A score within five. To compete with DualReplay, SmallReplay must be within five points on minimum pre-visit food and on food and A just before visit six. To show an added benefit over Quarter we require at least five points more food and at most five points lost on A before that visit.

## Results

| Food % | 40k A | 80k A | 120k A | 160k A | 200k A | 240k A | After visit six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 55.03 | 51.27 | 45.90 | 45.51 | 41.65 | 43.60 | 46.68 |
| DualReplay | 56.98 | 57.86 | 59.28 | 59.86 | 60.01 | 60.16 | 56.10 |
| SmallReplay | 56.93 | 59.38 | 60.84 | 60.50 | 60.40 | 60.11 | 61.52 |

| Training | Min pre-visit food % | Min A % | Pre-six food % | Pre-six A % | After food % | After A % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmallReplay | 56.93 | 87.63 | 60.11 | 87.97 | 61.52 | 87.95 |
| Replay | 41.65 | 87.01 | 43.60 | 89.52 | 46.68 | 89.25 |
| DualReplay | 56.98 | 87.04 | 60.16 | 87.63 | 56.10 | 87.67 |
| Quarter | — | — | 54.35 | 88.01 | — | — |

Quarter is shown at the same 240,000 A ticks. The other predictors had also seen 5,000 replay ticks by that point.

SmallReplay passed all three tests. From 55.91% food and 88.09% A at the fork, the lowest pre-visit food score was 56.93% and the lowest A score was 87.63%. It trailed DualReplay by 0.05 points on both food measures and led by 0.34 points on A before the last visit. Relative to Quarter at the same A exposure, replay added 5.76 points on food and cost 0.03 points on A. Differences use unrounded counts.

## Just before the last visit

| Food hits | 1001 | 3001 | 3002 | 3003 | Total of 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay | 232 | 211 | 225 | 225 | 893 |
| DualReplay | 315 | 295 | 314 | 308 | 1232 |
| SmallReplay | 305 | 298 | 315 | 313 | 1231 |
| Quarter | 285 | 263 | 279 | 286 | 1113 |

Each recording contributes 512 targets. These recordings test the same trained weights.

SmallReplay gained 118 hits over Quarter, with a gain on each recording. Against DualReplay it lost ten on recording 1001 and gained nine across the other three. The last visit then added 29 hits for SmallReplay while DualReplay lost 83. An immediate post-visit score alone would give a different impression of retention.

A lower learning rate plus this replay schedule was sufficient to match the split predictor at 240,000 A ticks under the planned tolerance. This is one training seed and one sample of old episodes. The advantage over Quarter clears the five-point threshold by 0.76 points and includes extra updates. The comparison does not establish that the two methods handle a new skill equally well.

## Reading the forecasts

![Examples from matched held-out histories and the corresponding predictions](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor alternated A and Discs for 960,000 ticks, or 900,480 updates, before the original fork. Its AdamW moments and clock carry over. A single six-layer Transformer takes 24 grayscale 64 × 64 frames and jointly predicts the next eight through the frozen [vm-00222 visual system](../00222-duration/README.md). Each complete 32-frame window gives one update on latent and pixel mean squared errors. Histories reset between episodes, giving 469 windows per 500 ticks. There is no weight decay or world label.

In A, all sixteen letters move one place to the right in reading order every seven ticks.

We tested the four open recordings 1001, 3001, 3002 and 3003. Letter scores count exact predictions at +7 over 128 grids, seven ages and sixteen cells per grid. Clear correct letters also require pixel RMSE within 20% of ink-to-paper contrast. The denominator is all 14,336 cells. Ages on a grid are correlated. Food accuracy counts positive template matches within two pixels of the true center at +8 on 2,048 targets. Undetected means no positive match within eight pixels along each axis. All rows below use each predictor’s last checkpoint. This study has one training seed. The final exam stayed closed.

| Predictor | Clear A % | Food hits | Food undetected |
| --- | ---: | ---: | ---: |
| SmallReplay | 86.40 | 1260 | 20 |

## Reproduction

From this directory, use the project CPU and GPU Python environments and the archived parent outputs. Choose an empty output directory.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
```

The CPU audit checks the training schedule, saved state, sampled losses and forecasts, and score counts. The restart check below compares the recorded losses for the first episode after every nonterminal checkpoint. When the next episode begins a Discs visit it checks both episodes of that visit. Use the same output and GPU.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
data="$HOME/data/research/visual-motor-agent"
for arm in SmallReplay
do
    "$HOME/venvs/vm-gpu/bin/python" -Bu ../dev/revisit_verify.py --out "$OUT" --arm "$arm" \
        --vision "$data/exp_00222" --tape "$data/exp_00196/tapes/discs_s1/frames.npy" \
        --discs "$data/exp_00241" --dual-replay "$data/exp_00251"
done
```

A clean export of `exp/vm-00254` matched the recorded source and configuration hashes and passed all 241 tests. Verification reused the recorded trajectories. We checked the first episode after each nonterminal save, including both episodes of any replay visit. The two recorded loss terms matched exactly on every sampled update. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Continue SmallReplay to a million A ticks on the same ordered replay episodes as the split predictor. Compare the lowest pre-visit food score, the late average and the immediate response to the final visit.
