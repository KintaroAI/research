# vm-00250 · Can the predictor acquire a third world?

**Complete · 2026-12-21.** Source `exp/vm-00250` · [Plan](../tasks/00265-third-rule.md) · [Training](../dev/balance_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/balance_scores.py) · [Audit](../dev/balance_check.py) · [Makefile](Makefile)

**Fast and slow weights first reached 70% substitution accuracy at the same sampled update as ordinary training and retained much more of Discs. All three methods lost the original shift rule.** After 96k ticks, Dual scored 88.04% on the new rule and 51.95% on food. Its shift score fell from 88.09% to 6.47%. The first episode explains why the learning rate still matters.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00250/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00250/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00250/images/accuracy.png) · [All scores and counts](/home/user/data/research/visual-motor-agent/exp_00250/summary.json)

![Accuracy by checkpoint on the open recordings](images/accuracy.png)

## Comparison

We gave the same trained predictor 192 consecutive episodes of an unfamiliar rule, [D from vm-00240](../00240-substitution/README.md). Every seven ticks, letters change in place according to the fixed cycle c → h → k → d → n → i → e → a → p → g → l → b → o → f → j → m → c. The predictor had never trained on D. The alphabet, timing and visual representation were familiar. Every arm received identical episodes with the same inherited optimizer moments, making 90,048 updates on the RTX 3090. No replay or additional practice of A or Discs.

Standard used ordinary AdamW at 0.00003, Reduced used ordinary AdamW at 0.0000075 and Dual used the [vm-00247 split](../00247-consolidate/README.md) at 0.00003. We recorded the first checkpoint to reach 70% on D. At 96k we required at least 70% on D, 60% joint correctness on disagreements, and losses of at most five points on A and ten on Discs from the fork.

The two letter histories end on **identical grids**. Their correct next grids disagree in 13,349 of 14,336 cells. Joint accuracy counts a disagreement as correct only if the predictor gets that cell right for both histories. This rules out using just the last frame to choose a common answer.

## Results

| Training | First D ≥ 70% | D % | Both % | A % | Food % | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 500 | 89.02 | 0.47 | 6.45 | 19.34 | No |
| Reduced | 500 | 88.13 | 0.55 | 6.54 | 49.90 | No |
| Dual | 500 | 88.04 | 0.43 | 6.47 | 51.95 | No |

First crossing is measured at scheduled checkpoints. Scores in the other columns are at 96k ticks.

None of the three methods met the combined criterion. All started near the 6.25% uniform baseline on D and cleared 70% by the first planned measurement at 500 ticks. At 96k, Reduced and Dual lost only 6.01 and 3.96 food points respectively, compared with 36.57 for Standard. Yet all three lost over 81 points on the original shift, with less than 1% joint accuracy on disagreements. The 2.05-point food difference between Dual and Reduced is uncertain on one seed.

## Inside the first episode

![Accuracy inside the first episode of substitution](images/onset.png)

After seeing the ordinary predictor's first 500-tick result, we [replayed the first episode](../dev/balance_onset.py) separately. This exploratory analysis measures when the change happened, leaving the original 96k decision intact. We kept 14 frozen states per arm. Every replay matched all 469 loss pairs and the final weights, AdamW moments, step and applicable slow state exactly. All eight predicted frames for both letter rules also matched at the two ends. The first update uses frames 1 through 32. Intermediate columns give the percentage of correct predictions at +7 and the percentage of disagreements where both predictions were correct.

| Updates | Ticks | Ord. D | Ord. A | Ord. both | Reduced D | Reduced A | Reduced both | Dual D | Dual A | Dual both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 6.80 | 88.09 | 0.20 | 6.80 | 88.09 | 0.20 | 6.80 | 88.09 | 0.20 |
| 1 | 32 | 6.78 | 87.99 | 0.19 | 6.79 | 88.05 | 0.19 | 6.78 | 87.99 | 0.19 |
| 4 | 35 | 6.66 | 83.96 | 0.17 | 6.77 | 87.89 | 0.17 | 6.65 | 83.98 | 0.16 |
| 8 | 39 | 4.18 | 10.27 | 0.07 | 6.79 | 86.56 | 0.19 | 4.20 | 10.44 | 0.07 |
| 16 | 47 | 5.56 | 5.88 | 0.06 | 5.70 | 55.49 | 0.13 | 5.57 | 5.91 | 0.05 |
| 32 | 63 | 21.60 | 10.36 | 0.50 | 4.81 | 7.72 | 0.06 | 21.39 | 10.50 | 0.52 |
| 48 | 79 | 43.65 | 6.83 | 0.42 | 9.04 | 15.29 | 0.13 | 43.10 | 6.97 | 0.39 |
| 64 | 95 | 55.61 | 5.57 | 0.22 | 10.88 | 20.58 | 0.17 | 55.02 | 5.53 | 0.24 |
| 96 | 127 | 77.48 | 6.34 | 0.28 | 20.01 | 16.39 | 0.33 | 77.18 | 6.31 | 0.25 |
| 128 | 159 | 82.69 | 6.33 | 0.34 | 30.27 | 9.90 | 0.38 | 82.58 | 6.33 | 0.34 |
| 192 | 223 | 86.72 | 6.33 | 0.40 | 54.01 | 6.28 | 0.28 | 86.73 | 6.40 | 0.43 |
| 256 | 287 | 87.40 | 6.32 | 0.44 | 66.82 | 6.49 | 0.40 | 87.29 | 6.31 | 0.45 |
| 384 | 415 | 88.56 | 6.32 | 0.48 | 78.81 | 6.61 | 0.37 | 88.25 | 6.34 | 0.49 |
| 469 | 500 | 88.30 | 6.37 | 0.48 | 80.64 | 6.59 | 0.44 | 88.23 | 6.44 | 0.52 |

At update eight, shift accuracy was already down to 10.27% for Standard and 10.44% for Dual. Reduced still scored 86.56% then, but fell to 7.72% by update 32. At update 96, Standard and Dual reached 77.48% and 77.18% on substitution. Reduced reached 20.01%. The first recorded D score above 70% was at update 96 for Standard and Dual and at 384 for Reduced. The actual crossing may have occurred between samples. This additional test distinguishes rapid adaptation from slow drift during familiar practice.

On the original shift histories at 96k, we can distinguish a wrong rule from other errors. This table restricts attention to cells where A and D demand different answers. The count of D answers uses the opposite-rule count after removing the correct answers on cells shared by the two rules.

| Training | Shift answer | Substitution answer | Other | Substitution % |
| --- | ---: | ---: | ---: | ---: |
| Standard | 138 | 10694 | 2517 | 80.11 |
| Reduced | 155 | 10596 | 2598 | 79.38 |
| Dual | 142 | 10672 | 2535 | 79.95 |

## Reading the forecasts

![Targets and model predictions for the same held-out examples at selected checkpoints](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor had alternated A and Discs for 960k ticks, or 900,480 updates. It retained the original AdamW state at the fork. One six-layer Transformer sees 24 grayscale 64 × 64 frames and predicts the next eight together. The [shared visual system](../00222-duration/README.md) stays frozen. One update uses the newest complete window, with latent and pixel mean squared errors, zero weight decay and no world label. Each 500-tick episode starts a new window and gives 469 updates.

For fast and slow training the original predictor becomes the initial slow component with zero fast residual. Each time AdamW updates their sum, slow weights move toward the candidate with a half-life of 3,000 updates and the remaining residual decays with a half-life of 1,000 updates. The sum predicts the next example.

The four open recordings are 1001, 3001, 3002 and 3003. For food and poison we test 2,048 targets each at +8. A hit requires a positive template match within two pixels of the true center. Undetected means no positive match within eight pixels along each axis. Hits count food only. In A, all 16 letters move one place to the right in reading order every seven ticks. We count exact letters at +7 across 128 grids at seven display ages, or 14,336 cells. Clear hits also need pixel RMSE within 20% of ink-to-paper contrast. Pages count fully correct grids out of 896. Ages on one grid are correlated. We kept the final exam closed.

| Training and ticks | Food % | Hits | Food undetected | Poison % | Poison undetected | A % | A clear % | A pages | D % | D clear % | D pages | Both % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 | 6.80 | 6.34 | 0 | 0.20 |
| Standard 500 | 55.76 | 1142 | 18 | 61.43 | 27 | 6.37 | 5.78 | 0 | 88.30 | 85.94 | 757 | 0.48 |
| Standard 3,000 | 55.81 | 1143 | 15 | 60.55 | 31 | 6.43 | 5.77 | 0 | 89.13 | 86.77 | 768 | 0.43 |
| Standard 12,000 | 55.13 | 1129 | 17 | 60.79 | 27 | 6.49 | 5.73 | 0 | 88.82 | 86.61 | 766 | 0.48 |
| Standard 24,000 | 52.00 | 1065 | 24 | 58.15 | 31 | 6.42 | 5.70 | 0 | 88.32 | 86.64 | 768 | 0.37 |
| Standard 48,000 | 43.16 | 884 | 44 | 51.32 | 63 | 6.50 | 5.78 | 0 | 88.86 | 86.28 | 768 | 0.49 |
| Standard 72,000 | 32.08 | 657 | 91 | 41.31 | 86 | 6.58 | 5.75 | 0 | 88.46 | 86.38 | 768 | 0.46 |
| Standard 96,000 | 19.34 | 396 | 145 | 33.84 | 101 | 6.45 | 5.70 | 0 | 89.02 | 86.42 | 768 | 0.47 |
| Reduced 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 | 6.80 | 6.34 | 0 | 0.20 |
| Reduced 500 | 55.62 | 1139 | 18 | 61.52 | 26 | 6.59 | 5.73 | 0 | 80.64 | 77.16 | 583 | 0.44 |
| Reduced 3,000 | 55.08 | 1128 | 17 | 60.50 | 30 | 6.46 | 5.85 | 0 | 89.06 | 86.58 | 760 | 0.63 |
| Reduced 12,000 | 54.88 | 1124 | 22 | 60.40 | 27 | 6.51 | 5.82 | 0 | 88.89 | 86.77 | 768 | 0.52 |
| Reduced 24,000 | 54.35 | 1113 | 21 | 60.30 | 26 | 6.52 | 5.82 | 0 | 88.48 | 86.53 | 768 | 0.52 |
| Reduced 48,000 | 53.27 | 1091 | 22 | 58.64 | 24 | 6.47 | 5.78 | 0 | 88.04 | 86.34 | 768 | 0.48 |
| Reduced 72,000 | 51.66 | 1058 | 24 | 57.42 | 21 | 6.56 | 5.78 | 0 | 88.28 | 86.43 | 768 | 0.55 |
| Reduced 96,000 | 49.90 | 1022 | 30 | 55.57 | 23 | 6.54 | 5.76 | 0 | 88.13 | 86.39 | 768 | 0.55 |
| Dual 0 | 55.91 | 1145 | 19 | 61.62 | 22 | 88.09 | 86.10 | 761 | 6.80 | 6.34 | 0 | 0.20 |
| Dual 500 | 56.10 | 1149 | 16 | 61.87 | 27 | 6.44 | 5.78 | 0 | 88.23 | 85.97 | 758 | 0.52 |
| Dual 3,000 | 56.45 | 1156 | 15 | 62.21 | 26 | 6.48 | 5.79 | 0 | 88.94 | 86.66 | 766 | 0.51 |
| Dual 12,000 | 55.96 | 1146 | 18 | 62.26 | 23 | 6.46 | 5.80 | 0 | 89.15 | 87.00 | 767 | 0.51 |
| Dual 24,000 | 55.76 | 1142 | 18 | 61.77 | 22 | 6.45 | 5.78 | 0 | 88.51 | 86.45 | 768 | 0.45 |
| Dual 48,000 | 55.13 | 1129 | 18 | 61.28 | 21 | 6.39 | 5.75 | 0 | 88.07 | 86.34 | 767 | 0.43 |
| Dual 72,000 | 54.10 | 1108 | 19 | 59.96 | 22 | 6.41 | 5.81 | 0 | 88.15 | 86.38 | 768 | 0.42 |
| Dual 96,000 | 51.95 | 1064 | 22 | 58.45 | 29 | 6.47 | 5.82 | 0 | 88.04 | 86.16 | 768 | 0.43 |

On around four in five disagreements each predictor used the substitution answer even when shown a shift history. The older [alternating A and D experiment](../00240-substitution/README.md) exceeded 86% joint accuracy after extensive mixed practice. The architecture can represent both rules under another training schedule. This comparison does not isolate the influence of earlier Discs training, or tell us how quickly the shift could be relearned.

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

To reproduce the separate early replay from this directory, use the same trained outputs.

```sh
DATA="$HOME/data/research/visual-motor-agent"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
(cd ../dev && ./venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_onset.py)
"$HOME/venvs/vm-gpu/bin/python" -B ../dev/balance_onset.py --out "$OUT" --vision "$DATA/exp_00222" --discs "$DATA/exp_00241"
../dev/venv/bin/python -B ../dev/onset_plot.py --out "$OUT"
```

The independent audit regenerates training histories, checks starting weights, optimizer state and clocks, samples losses and forecasts and recounts the open scores. These results are exploratory and use one training seed.

A clean export of `exp/vm-00250` matched the recorded source and configuration hashes and passed all 190 main tests and the additional onset test. The first-episode replay and intermediate images also matched. Repeating the three acquisition runs reproduced every checkpoint and training trace byte for byte. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Mix a small fixed budget of old shift episodes into D training and compare it with the same amount of old Discs replay. Track joint correctness as well as both individual scores. A separate return test can measure whether A is still easier to relearn than it was to acquire.
