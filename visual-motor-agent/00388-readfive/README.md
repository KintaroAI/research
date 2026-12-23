# vm-00388 · Choosing by pixel error recovered a narrow miss on A

**Complete · 2026-12-22.** Source `exp/vm-00388` · [Plan](../tasks/00403-readfive.md) · [Readers](../dev/readfive.py) · [Audit](../dev/readfive_check.py) · [Movie](../dev/readfive_media.py) · [Makefile](Makefile)

Reusing the exact same forecasts, the pixel-only reader passed all six runs. The original combined error passed five, and latent error alone passed four. The deciding improvement cleared the A floor by just 40 letters out of 14,336. The second difficult case got slightly worse.

[Watch the comparison by display age](/home/user/data/research/visual-motor-agent/exp_00388/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00388/summary.json)

![Minimum A score and the breakdown by display age on two difficult checkpoints](images/accuracy.png)

## Change only the reader

We used both training policies from [vm-00377](../00377-liveonce/README.md), [vm-00381](../00381-onceagain/README.md) and [vm-00383](../00383-oncefresh/README.md). Each trained one of five independent pretrained Transformers every 16 ticks. Greedy used the lowest observed error. Quarter required an improvement of more than 25% to replace the incumbent. All trained using the combined error. The frozen encoder, decoder, learned weights, updates and original live forecasts stay unchanged.

For each open query, each model used the first 16 frames to predict the eight frames already visible at the time of routing. We choose the smallest observed mean squared error using the latent and pixel terms added together (Sum), or just one term (Latent or Pixels). Ties go to the lowest index. The selected model uses all 24 observed frames to predict eight new frames. The choice uses no age, world ID or future answer.

A shifts the letter grid. D changes the letters by substitution. Both end on the same observed board. Each test scores 896 histories of 16 cells at +7. Joint counts cases where both answers are right on the 13,349 cells where they differ. In the moving Discs world, food and poison each count 2,048 objects within two pixels at +8.

## Minimum scores

A, food and poison cover all nine checks at 0, 500, 1k, 3k, 6k, 12k, 24k, 36k and 48k ticks. D and joint minima cover the last three. Pass requires A ≥80% and food ≥45% throughout, D ≥80% and joint ≥60% at the last three, with three separate qualified models available then. Changing the reader leaves that last condition unchanged. First is the earliest sampled tick with all four scores above or at their thresholds. That can precede a later miss.

| Recording and training | Reader | First | A | D | Joint | Food | Poison | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 Greedy | Sum | 6,000 | 87.44 | 86.43 | 85.83 | 55.91 | 61.62 | Pass |
|  | Latent | 6,000 | 86.89 | 86.43 | 85.83 | 55.91 | 61.62 | Pass |
|  | Pixels | 6,000 | 87.84 | 86.43 | 85.84 | 55.91 | 61.62 | Pass |
| 324 Quarter | Sum | 6,000 | 87.70 | 86.30 | 84.99 | 55.91 | 61.62 | Pass |
|  | Latent | 6,000 | 86.16 | 86.30 | 83.65 | 55.91 | 61.62 | Pass |
|  | Pixels | 6,000 | 87.69 | 86.30 | 85.86 | 55.81 | 61.62 | Pass |
| 321 Greedy | Sum | 6,000 | 77.19 | 86.71 | 75.56 | 55.91 | 61.57 | Miss |
|  | Latent | 6,000 | 77.19 | 86.71 | 75.56 | 55.91 | 61.62 | Miss |
|  | Pixels | 6,000 | 80.28 | 86.71 | 78.68 | 55.91 | 61.62 | Pass |
| 321 Quarter | Sum | 12,000 | 86.56 | 86.87 | 85.92 | 55.91 | 61.52 | Pass |
|  | Latent | 12,000 | 86.56 | 86.87 | 85.92 | 55.91 | 61.57 | Pass |
|  | Pixels | 12,000 | 86.61 | 86.87 | 85.92 | 55.91 | 61.62 | Pass |
| 395 Greedy | Sum | 6,000 | 81.73 | 87.71 | 83.67 | 55.91 | 61.62 | Pass |
|  | Latent | 6,000 | 77.03 | 87.71 | 83.41 | 55.71 | 61.62 | Miss |
|  | Pixels | 6,000 | 84.66 | 87.71 | 83.86 | 55.91 | 61.62 | Pass |
| 395 Quarter | Sum | 12,000 | 80.76 | 88.04 | 79.28 | 55.57 | 61.62 | Pass |
|  | Latent | 12,000 | 82.09 | 88.04 | 80.64 | 55.91 | 61.62 | Pass |
|  | Pixels | 12,000 | 80.57 | 88.04 | 79.09 | 55.62 | 61.62 | Pass |

Only A failed. Latent repeated the Sum failure and added a drop to 77.03% on recording 395 with Greedy at 12k. No reader changed the first passing tick.

## What actually changed

**Recording 321, Greedy at 24k.** T3 still answered 87.90% of A correctly on its own. Sum sent 768 histories to T3 and all 128 at display age four to T5. Pixels redirected 36 of those 128 to T4. That recovered 443 letters, bringing age-four accuracy from 25.05% to 46.68% and overall A from 77.19% to 80.28%. That is 11,509 correct with 11,469 needed. Joint rose from 75.56% to 78.68%. D remained at 88.87%.

**Recording 395, Quarter at 36k.** Pixels changed 73 A selections. Six of those changes were at age four, where they cost 28 correct letters and reduced accuracy from 50.05% to 48.68%. Overall A fell from 80.76% to 80.57% and joint from 79.28% to 79.09%. Latent did better at this checkpoint with 82.09% A.

Across all 54 checks there were 48,384 selections for each letter world and 55,296 for Discs. Compared with Sum, Latent changed 2,525 A, 262 D and 4,273 Discs selections. Pixels changed 4,283 A, 350 D and 11,053 Discs selections. Across the 18 late readings Pixels improved A nine times, reduced it five times and left it unchanged four times. Its mean differences in percentage points were +0.28 A, zero D, +0.16 joint, −0.04 food and +0.03 poison. These are repeated measurements of the same questions.

## Where changing the reader may help

Age zero means the last frame has just changed to a new board. At age four, that board has been visible for five ticks. Each group contains 2,048 letters. The first score column averages Pixels over the 18 late readings. For a diagnostic, at each reading and age we also took the highest score among the five models forced to answer that entire group, separately by rule. The last two columns summarize those 18 best scores. This diagnostic uses the answers and gives no bound on a reader that can switch on every history.

| Age | Rule | Pixels mean | Best model mean | Best model peak |
| --- | ---: | ---: | ---: | ---: |
| 0 | A | 17.58 | 18.46 | 23.88 |
| 0 | D | 18.12 | 18.19 | 28.66 |
| 4 | A | 89.63 | 100.00 | 100.00 |
| 4 | D | 100.00 | 100.00 | 100.00 |

At age four at least one predictor was perfect for each rule at every late reading. At age zero even the best single predictor struggled. Choosing among existing predictors looks more promising at age four. Measuring what the frozen vision system retains when a board first changes is a separate question.

## Limits and checks

This exploratory comparison was motivated by a known miss on the same open questions. The three recordings share one starting checkpoint. The six runs are paired, with no new live forecasts, weight updates or training replay. A better open reader may still choose poorly when used to assign training. The closed exam stayed sealed.

The original choices by count and percentages matched the archived Sum results. The independent audit checked 294 input hashes, including all 183 cached forecast files, against the release manifests. It recomputed all 486 selection vectors, 162 readings and distinct-model checks directly from saved errors and forecasts.

From this directory with the project environments and archives vm-00377, vm-00381 and vm-00383, run

```sh
export OUT="$(mktemp -d)"
make test run
```

This is a CPU-only analysis. The comparison uses summary.json, the state and test files, and all cached forecasts from both policies. The age diagnostics use the forced models' pairs.ages entries in the original tests.

A clean export of `exp/vm-00388` matched the source manifest and passed 26 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

On an unseen recording keep the training router fixed, log both readers prospectively and compare the age-four choices. Separately compare visible-board reconstruction and prediction at age zero before changing training.
