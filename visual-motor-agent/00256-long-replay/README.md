# vm-00256 · Can replay protect Discs for a million letter ticks?

**Complete · 2026-12-21.** Source `exp/vm-00256` · [Plan](../tasks/00271-long-replay.md) · [Training](../dev/revisit_train.py) · [Forecasts](../dev/cross_eval.py) · [Scoring](../dev/revisit_scores.py) · [Audit](../dev/revisit_check.py) · [Restart check](../dev/revisit_verify.py) · [Makefile](Makefile)

**After one million letter ticks, the predictor with replay still found food at 55.96% accuracy, almost exactly the starting 55.91%.** The same fast and slow method without replay had fallen to 17.77%. We measured this after 40,000 consecutive letter ticks since the last reminder, just before visit 25. That visit immediately reduced combined accuracy to 44.24%, while the slow weights alone reached 57.18%.

[Explore forecasts](/home/user/data/research/visual-motor-agent/exp_00256/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00256/videos/forecast.mp4) · [Accuracy chart](/home/user/data/research/visual-motor-agent/exp_00256/images/accuracy.png) · [Scores and counts](/home/user/data/research/visual-motor-agent/exp_00256/summary.json)

![Accuracy across the scheduled checkpoints](images/accuracy.png)

## Comparison

Can sparse replay keep the old motion skill intact throughout a million ticks of A? We continued [DualReplay](../00251-dual-replay/README.md) immediately after its sixth visit. Visits restored the combined and slow weights, the nonzero fast residual and the full AdamW state. Training stayed on the RTX 4090 at 0.00003. VisitSlow evaluates the slow component alone at selected checkpoints, rounded to float32 for prediction. It has no separate training.

The schedule uses two old 500-tick Discs episodes after every 40,000 ticks of A. We kept the original twelve episode IDs and selected 38 more without replacement from the remaining Discs episodes with NumPy seed 271. The continuation used A episodes 2400 through 3919, matching [Long](../00252-long-dual/README.md) without replay. It added 760,000 A ticks and 19,000 replay ticks, for 730,702 more updates. The full schedule includes 1,000,000 A ticks and 25,000 replay ticks.

Protection requires the lowest pre-visit food and lowest measured combined A scores to stay within ten and five percentage points of the original fork, respectively. The mean food score before visits 21–25 may trail visits 6–10 by at most five points. At a million A ticks before visit 25 we require at least ten points more food than Long and at most five points lost on A.

## Results

| Predictor and timing | A % | Food % |
| --- | ---: | ---: |
| Original fork | 88.09 | 55.91 |
| Long at 1M A | 89.36 | 17.77 |
| Before visit 25, Visits | 89.31 | 55.96 |
| Before visit 25, VisitSlow | 89.24 | 55.96 |
| After visit 25, Visits | 89.27 | 44.24 |
| After visit 25, VisitSlow | 89.22 | 57.18 |

All three planned checks passed. Food accuracy never fell below 55.76% at a pre-visit check. The lowest measured A score was 87.04%. Mean food accuracy slipped from 59.16% before visits 6–10 to 56.50% before visits 21–25, a 2.66-point decline within the five-point limit.

Before visit 25, replay had added 38.18 percentage points on food at a cost of 0.06 points on A versus Long, using unrounded scores. Both predictors saw the same million letter ticks. Visits had already received 24,000 additional ticks of stored Discs, so the comparison includes extra optimizer steps. It leaves open whether ordinary training at a lower learning rate with replay can do as well over a million ticks.

## Before each replay visit

| Visit | A ticks | Combined A % | Combined food % | Slow A % | Slow food % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 40,000 | 87.50 | 56.98 | — | — |
| 2 | 80,000 | 87.04 | 57.86 | — | — |
| 3 | 120,000 | 87.50 | 59.28 | — | — |
| 4 | 160,000 | 88.10 | 59.86 | — | — |
| 5 | 200,000 | 87.59 | 60.01 | — | — |
| 6 | 240,000 | 87.63 | 60.16 | — | — |
| 7 | 280,000 | 87.41 | 59.52 | — | — |
| 8 | 320,000 | 87.35 | 59.08 | — | — |
| 9 | 360,000 | 87.78 | 59.18 | — | — |
| 10 | 400,000 | 87.54 | 57.86 | 87.45 | 58.98 |
| 11 | 440,000 | 87.47 | 57.62 | — | — |
| 12 | 480,000 | 87.67 | 57.47 | — | — |
| 13 | 520,000 | 87.76 | 58.35 | — | — |
| 14 | 560,000 | 87.95 | 57.37 | — | — |
| 15 | 600,000 | 88.07 | 58.11 | 88.33 | 58.25 |
| 16 | 640,000 | 88.80 | 56.59 | — | — |
| 17 | 680,000 | 88.53 | 57.32 | — | — |
| 18 | 720,000 | 89.31 | 56.79 | — | — |
| 19 | 760,000 | 89.20 | 55.76 | — | — |
| 20 | 800,000 | 89.67 | 56.64 | 89.01 | 57.42 |
| 21 | 840,000 | 89.23 | 56.88 | — | — |
| 22 | 880,000 | 89.32 | 56.35 | — | — |
| 23 | 920,000 | 88.73 | 57.28 | — | — |
| 24 | 960,000 | 88.93 | 56.05 | — | — |
| 25 | 1,000,000 | 89.31 | 55.96 | 89.24 | 55.96 |

The first six rows come from DualReplay. Later rows come from Visits. A dash indicates no slow measurement in this study. The earlier report includes a separate slow-only check around visit six. The starting state for this continuation is after visit six.

The final replay visit cost the combined predictor 240 food hits. Slow weights alone gained 25. Both started that visit at 1,146 hits. Combined accuracy went down on all four recordings, while slow accuracy rose on all four. A similar immediate drop for the combined predictor followed visit six. We have no later measurement after visit 25, so we cannot tell how long this last drop lasts.

## Did the same targets stay correct?

This exploratory check pairs the same 2,048 food targets across two sets of forecasts. The last two columns count targets where only the first predictor or only the second predictor hit the correct location.

| Comparison in order | Both hit | First only | Second only |
| --- | ---: | ---: | ---: |
| Fork to Long at 1M | 302 | 843 | 62 |
| Fork to Visits before visit 25 | 930 | 215 | 216 |
| Long at 1M to Visits before visit 25 | 307 | 57 | 839 |
| Visits before to after visit 25 | 743 | 403 | 163 |
| VisitSlow before to after visit 25 | 1,117 | 29 | 54 |

Replay kept 930 of the original 1,145 hits. The total stayed close to the starting score because 216 gains offset 215 losses. Without replay only 302 of those original hits remained correct.

## Reading the forecasts

![Examples from matched held-out histories and the corresponding predictions](images/forecast.png)

The [vm-00241](../00241-discs/README.md) seed 1 predictor alternated A and Discs for 960,000 ticks, or 900,480 updates, before the original fork. Its AdamW moments and clock carry over. A single six-layer Transformer takes 24 grayscale 64 × 64 frames and jointly predicts the next eight through the frozen [vm-00222 visual system](../00222-duration/README.md). Each complete 32-frame window gives one update on latent and pixel mean squared errors. Histories reset between episodes, giving 469 windows per 500 ticks. There is no weight decay or world label.

The slow weights start as a copy of the predictor at the original fork. AdamW updates the sum of fast and slow weights. The usual slow transfer moves toward the candidate with a half-life of 3,000 updates. The remaining fast residual decays with a half-life of 1,000 updates. The combined weights predict the next example.

In A, all sixteen letters move one place to the right in reading order every seven ticks.

We tested the four open recordings 1001, 3001, 3002 and 3003. Letter scores count exact predictions at +7 over 128 grids, seven ages and sixteen cells per grid. Clear correct letters also require pixel RMSE within 20% of ink-to-paper contrast. The denominator is all 14,336 cells. Ages on a grid are correlated. Food accuracy counts positive template matches within two pixels of the true center at +8 on 2,048 targets. Undetected means no positive match within eight pixels along each axis. All rows below use each predictor’s last checkpoint. This study has one training seed. The final exam stayed closed.

| Predictor | Clear A % | Food hits | Food undetected |
| --- | ---: | ---: | ---: |
| Visits | 86.93 | 906 | 39 |
| VisitSlow | 86.91 | 1171 | 24 |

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
for arm in Visits VisitSlow
do
    "$HOME/venvs/vm-gpu/bin/python" -Bu ../dev/revisit_verify.py --out "$OUT" --arm "$arm" \
        --vision "$data/exp_00222" --tape "$data/exp_00196/tapes/discs_s1/frames.npy" \
        --discs "$data/exp_00241" --dual-replay "$data/exp_00251"
done
```

<details>
<summary>Recount the paired food hits from the saved forecasts</summary>

Use the same OUT as above. Each row gives the joint, first-only and second-only counts in table order.

```sh
export DISCS="$data/exp_00241" LONG="$data/exp_00252"
PYTHONPATH=../dev ../dev/venv/bin/python -B - <<'PYTHON'
import os
from pathlib import Path
import numpy as np
import cross_discs as C

def hits(root, name, tick):
    with np.load(Path(os.environ[root])/name/f"Discs_forecast_{tick}.npz") as f:
        images = f["pixels"][:, 7]
    found = []
    for i, seed in enumerate(C.OPEN):
        exam, episode, start = C._recording(seed)
        block = images[i*C.PER_RECORDING:(i+1)*C.PER_RECORDING]
        dist, seen, kinds = C.W.read_things(exam, episode, start+7, block[:, None])
        mask = np.asarray(kinds) == "food"
        found.append(seen[mask, :, 0] & (dist[mask, :, 0] <= C.W.HOLD))
    return np.stack(found)

def compare(old, new):
    print((old & new).sum(), (old & ~new).sum(), (~old & new).sum())

fork = hits("DISCS", "Run", 960000)
control = hits("LONG", "Long", 760000)
combined = hits("OUT", "Visits", 778000)
compare(fork, control)
compare(fork, combined)
compare(control, combined)
compare(combined, hits("OUT", "Visits", 779000))
compare(hits("OUT", "VisitSlow", 778000), hits("OUT", "VisitSlow", 779000))
PYTHON
```

</details>

A clean export of `exp/vm-00256` matched the recorded source and configuration hashes and passed all 241 tests. Verification reused the recorded trajectories. We checked the first episode after each nonterminal save, including both episodes of any replay visit. The two recorded loss terms matched exactly on every sampled update. All forecasts, the summary, figures, video and interactive gallery matched exactly. The independent CPU audit also passed.

## Next

Extend [quarter-rate replay](../00254-quarter-replay/README.md) to the same million A ticks and identical stored episodes. Measure both predictors immediately before and after each visit, and again after 500, 2,000 and 10,000 A ticks to track recovery.
