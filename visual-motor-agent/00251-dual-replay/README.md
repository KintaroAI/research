# vm-00251 · Does replay add to fast and slow weights?

**Complete · 2026-12-21.** Source `exp/vm-00251` · [Plan](../tasks/00266-dual-replay.md) · [Training](../dev/balance_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/balance_scores.py) · [Audit](../dev/balance_check.py) · [Makefile](Makefile)

**Fast and slow weights plus stored episodes scored 60.16% on Discs just before the last replay visit.** At the same 240k letter ticks the split predictor without replay scored 54.25% and ordinary training with replay scored 43.60%. Immediately after the last visit the combined score fell to 56.10%. The slow weights alone still scored 60.50%.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00251/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00251/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00251/images/accuracy.png) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00251/summary.json)

![Accuracy by checkpoint on the open recordings](images/accuracy.png)

## Comparison

DualReplay added the exact [vm-00246](../00246-replay/README.md) replay schedule to the [vm-00247](../00247-consolidate/README.md) fast and slow model. After every 40k A ticks we revisited two complete 500-tick episodes drawn from the original 960 Discs episodes without replacement. The twelve episode indices and order match Replay. These were dedicated updates on old observations. We used no new Discs frames in training. Both replay arms made 230,748 updates in 246k ticks. Live trained on the same 240k A ticks alone for 225,120 updates. All ran on the RTX 4090 with AdamW at 0.00003.

Protection requires the lowest pre-visit food score and the lowest A score at any checkpoint to stay within ten and five percentage points of their initial values, respectively. For evidence that replay adds to fast and slow weights, we required at least five points more food accuracy than Live at equal A exposure just before visit six, losing at most five points of A. By then DualReplay had received five visits, or 5,000 extra ticks.

## Results

| Training | 40k A | 80k A | 120k A | 160k A | 200k A | 240k A | After visit six | Min A % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay | 55.03 | 51.27 | 45.90 | 45.51 | 41.65 | 43.60 | 46.68 | 87.01 |
| DualReplay | 56.98 | 57.86 | 59.28 | 59.86 | 60.01 | 60.16 | 56.10 | 87.04 |

The six A columns show food accuracy just before each visit. The seventh score is after the final visit. All values are percentages.

Both tests passed. The lowest pre-visit score was 56.98% with the split predictor, 15.33 percentage points above ordinary replay. Its minimum A score was 87.04%. Before the final visit it led the split predictor without replay by 5.91 points on food with essentially the same A score. The lead was positive on all four recordings. The first measurement in the table precedes any replay, so the difference at 40k cannot be a replay effect.

The added-benefit margin cleared the five-point requirement by just 0.91 points on one seed. Replay also added training steps. A matched replay budget with quarter-rate AdamW would test how much the separate components contribute.

## Reading the forecasts

![Targets and model predictions for the same held-out examples at selected checkpoints](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor had alternated A and Discs for 960k ticks, or 900,480 updates. It retained the original AdamW state at the fork. One six-layer Transformer sees 24 grayscale 64 × 64 frames and predicts the next eight together. The [shared visual system](../00222-duration/README.md) stays frozen. One update uses the newest complete window, with latent and pixel mean squared errors, zero weight decay and no world label. Each 500-tick episode starts a new window and gives 469 updates.

For fast and slow training the original predictor becomes the initial slow component with zero fast residual. Each time AdamW updates their sum, slow weights move toward the candidate with a half-life of 3,000 updates and the remaining residual decays with a half-life of 1,000 updates. The sum predicts the next example.

The four open recordings are 1001, 3001, 3002 and 3003. For food and poison we test 2,048 targets each at +8. A hit requires a positive template match within two pixels of the true center. Undetected means no positive match within eight pixels along each axis. Hits count food only. In A, all 16 letters move one place to the right in reading order every seven ticks. We count exact letters at +7 across 128 grids at seven display ages, or 14,336 cells. Clear hits also need pixel RMSE within 20% of ink-to-paper contrast. Pages count fully correct grids out of 896. Ages on one grid are correlated. We kept the final exam closed.

Times include the replay visits. The first six post-fork measurements occur **before** the visits.

| Training and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DualReplay 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 |
| DualReplay 40,000 | 56.98 | 1167 | 17 | 64.31 | 17 | 87.50 | 86.27 | 764 |
| DualReplay 81,000 | 57.86 | 1185 | 16 | 66.55 | 17 | 87.04 | 86.15 | 767 |
| DualReplay 122,000 | 59.28 | 1214 | 14 | 66.89 | 10 | 87.50 | 86.27 | 759 |
| DualReplay 163,000 | 59.86 | 1226 | 13 | 66.80 | 13 | 88.10 | 86.50 | 767 |
| DualReplay 204,000 | 60.01 | 1229 | 16 | 67.29 | 16 | 87.59 | 86.27 | 768 |
| DualReplay 245,000 | 60.16 | 1232 | 16 | 66.26 | 20 | 87.63 | 86.32 | 767 |
| DualReplay 246,000 | 56.10 | 1149 | 25 | 63.38 | 42 | 87.67 | 86.30 | 766 |

The final 1,000 ticks of replay reduced the combined food score by 83 hits out of 2,048. We therefore [read the saved slow weights alone](../dev/replay_slow.py) as an exploratory diagnostic. The slow predictor scored 1,238 hits before the visit and 1,239 afterward, or 60.45% and 60.50%. Individual targets changed. The slow predictor kept 1,196 hits, lost 42 and gained 43. Its starting forecast exactly reproduced the initial combined predictor. We used the same vision model and rounded only the slow predictor weights to float32 for inference.

The drop immediately after replay was visible only with the fast residual active. These measurements cannot establish how long the drop lasts, or whether the benefit would generalize to a different replay sample. We also have no matched quarter-rate replay arm.

## Reproduction

Use the project CPU and GPU Python environments and the archived parent outputs. From this directory use a fresh destination.

```sh
export OUT="$(mktemp -d)"
make test parity
make run score
make tables check media
make verify
../dev/venv/bin/python -B ../dev/balance_plot.py --out "$OUT"
```

The independent audit regenerates training histories, checks starting weights, optimizer state and clocks, samples losses and forecasts and recounts the open scores. These results are exploratory and use one training seed.

For the separate slow-only follow-up, use the same output folder and frozen vision. [Diagnostic counts](/home/user/data/research/visual-motor-agent/exp_00251/diagnostic/summary.json) include all four recordings.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$HOME/venvs/vm-gpu/bin/python" -B ../dev/replay_slow.py --out "$OUT" --vision "$HOME/data/research/visual-motor-agent/exp_00222" --dest "$OUT/diagnostic"
```

A clean export of `exp/vm-00251` matched the recorded source and configuration hashes and passed all 190 tests. Repeating training with consolidation and replay reproduced all combined and slow checkpoints and the training trace byte for byte. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Measure the combined and slow predictors during and after every replay visit. Compare with quarter-rate AdamW on exactly the same replay schedule, and repeat the comparison with another draw of old episodes.
