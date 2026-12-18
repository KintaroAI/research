# vm-00190 · Fast and slow weights after a world switch

**Complete, pending tag · 2026-12-17.** Source pending · [Task 00204](../tasks/00204-fast-consolidation.md) · [Makefile](Makefile) · [Training](../dev/consolidation.py) · [Evaluation](../dev/consolidation_eval.py)

**Fast and slow weights delayed some forgetting, but neither method preserved the first skill at 20k ticks. We stopped at the pilot.** After switching from Discs to Breakout, decay alone located 4 of 4,096 old food targets and constant transfer located 3. They also learned ball tracking more slowly. Ordinary training reached 63.95% on the new ball task, against 10.20% with decay alone and 29.45% with constant transfer. In the opposite order all three scored zero on the old ball task by the first check at 2k ticks.

The useful distinction is between **what the slow weights still know** and **what the combined model can use**. After 2k ticks on Discs, Constant's slow weights alone located 82.72% of balls. Adding the fast changes gave 0.00% on those same starts. By 15k the slow weights alone also scored zero. This is evidence for temporarily inaccessible skill, followed by deterioration in the slow component under constant transfer.

The tables show accuracy 16 frames ahead at the 20k endpoint, then the decision to continue training. Before is frozen at the switch. Decay and Constant use both weight components. Slow uses Constant's slow weights alone.

| Order | Target | Before | Ordinary | Decay | Constant | Slow |
| --- | --- | --- | --- | --- | --- | --- |
| Breakout → Discs | Old ball | 84.90% | 0.00% | 0.00% | 0.00% | 0.00% |
| Breakout → Discs | New food | 0.00% | 7.25% | 4.15% | 5.10% | 1.42% |
| Discs → Breakout | Old food | 34.23% | 0.00% | 0.10% | 0.07% | 0.46% |
| Discs → Breakout | New ball | 0.00% | 63.95% | 10.20% | 29.45% | 3.12% |

| First world | Model | Old vs Ordinary | New vs Ordinary | New vs Before | Extend |
| --- | --- | --- | --- | --- | --- |
| Breakout | Decay | unresolved | unresolved | unresolved | No |
| Breakout | Constant | unresolved | unresolved | ahead | No |
| Discs | Decay | unresolved | behind | ahead | No |
| Discs | Constant | unresolved | behind | ahead | No |

## What changed at the switch

We restarted from the four 120k-tick switch states of [vm-00187](../00187-rehearsal/README.md). The model watched either a scripted game of Breakout or moving food and poison discs. We restored the same weights, AdamW moments, step counters and random states for all three continuations of each switch. Seeds 1 and 2 each ran both orders. We reran Ordinary on the available RTX 3090 so seed 2 also had a control on the same card.

All 12 runs saw only the second world for 20k ticks. Each made 19,969 training updates, starting on tick 32. One update uses the newest 32-frame window plus seven windows sampled with replacement from all complete windows so far in that world. The newest window can appear again. **Zero old-world replay still includes seven current-world draws.** The learning rate was 0.0003 with zero AdamW weight decay.

The unmasked [Eight model](../dev/latent_wm.py) uses 64 × 64 grey frames. The encoder compresses 24 frames to six grids of 4 × 4 tokens. A six-layer transformer predicts two more grids in one pass, and the decoder renders eight frames. We train the encoder and decoder on reconstruction and future images, and the transformer on future codes and images. At evaluation the model continues from its predicted codes in blocks of eight. There is no iterative refinement within a block.

**Ordinary** takes the original AdamW step. **Decay** and **Constant** split all 4,113,348 learned parameters across the encoder, transformer and decoder into slow weights S and fast changes F. Both predict with W = S + F. S starts at the switch weights and F starts at zero. The two optimizers still see W. Let Δ be the displacement they compute at W on the current batch.

```text
eligible = 2^(−1/1000) × F
transfer = rate × eligible
S_next   = S + transfer
F_next   = eligible − transfer + Δ
```

Decay uses rate 0. Constant transfers 0.0001 of the eligible changes per update. The same transfer goes into S and comes out of F, so the combined weights immediately become S + eligible + Δ. Transfer affects later steps because only F decays. With no later updates to a parameter, an isolated change would leave about 12.6% in S in the long run under Constant. We also score **Slow**, the slow component of Constant used alone. Decay's slow component stays identical to the switch weights by construction. **Before** is that original model, scored once on each world.

## How to read the comparisons

Each checkpoint starts from 64 real observations, uses the last 24, then forecasts 100 frames without observations or learning. The open recordings are 1001 and 3001–3003 with 256 starts each. Recording 2001 stayed closed. At +16 each model and seed has 2,048 food targets or 1,010 fully visible active balls. A hit requires a detection within two pixels of the true position. Missing detections count as misses. Percentages weight recordings and seeds equally.

We fixed the decision at **20k new ticks, 16 frames ahead**. A lead requires a gain of at least three percentage points on both seeds in at least three of the same four recordings. A deficit uses the reverse rule. Unresolved differences do not establish equivalence. A method qualifies for 120k only if its combined weights beat Ordinary on the original task, have no measured deficit against Ordinary on the new task, and beat Before on the new task. Passing in either order suffices.

For a separate check we average the five matched saves at 2k, 5k, 10k, 15k and 20k. The omission count shows how often leaving out one save preserved the decision on this average. Before stays fixed. With two seeds these are exploratory comparisons.

In each section the horizon columns show endpoint percentages, with the five-save mean at +16 alongside. The charts scale food accuracy to 50% and ball accuracy to 100%. Overlapping curves and rounding to one decimal can hide small differences. The paired table gives the two seeds' endpoint differences in percentage points and the decisions at the endpoint and across saves. Stable counts matching leave-one-out decisions out of five. The last table gives +16 endpoint diagnostics. Missing is the percentage of eligible targets with no detection. Centre uses an alternate food position reader. The secondary object is the paddle in Breakout and poison in Discs. RMSE measures full-frame error on grey levels from 0 to 255.

## Breakout first, then Discs

The original model scored 84.90% on balls. Ordinary, Decay and Constant each missed every eligible ball at +16 at all five checks. The gap already existed at 2k, so these saves cannot locate its onset. With Decay the original model remained intact inside the frozen slow component throughout. With Constant, slow-only ball accuracy fell from 82.72% at 2k to 67.87% at 5k, 12.82% at 10k and zero at both later saves.

On new food, Ordinary reached 7.25%, Decay 4.15% and Constant 5.10%. The +16 comparisons to Ordinary were unresolved. At +8 both split methods fell behind Ordinary at 20k. The new food score of the slow component alone reached just 1.42% at +16. Its loss of ball skill did not buy much food accuracy.

![Both seeds lost ball tracking in the combined model by 2k. Slow-only tracking fell to zero by 15k.](images/court_first.png)

| Target | Model | +8 | +16 | +32 | +64 | +100 | Five-save +16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old ball | Before | 93.13 | 84.90 | 54.34 | 19.51 | 7.66 | 84.90 |
| Old ball | Ordinary | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Old ball | Decay | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Old ball | Constant | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Old ball | Slow | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 32.68 |
| New food | Before | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| New food | Ordinary | 36.11 | 7.25 | 1.10 | 0.44 | 0.20 | 3.53 |
| New food | Decay | 27.56 | 4.15 | 0.34 | 0.10 | 0.27 | 2.39 |
| New food | Constant | 28.03 | 5.10 | 0.73 | 0.37 | 0.54 | 2.74 |
| New food | Slow | 11.69 | 1.42 | 0.17 | 0.15 | 0.17 | 0.33 |

| Target | Difference at +16 | Seed 1 | Seed 2 | 20k | Five saves | Stable |
| --- | --- | --- | --- | --- | --- | --- |
| Old ball | Decay − Ordinary | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Old ball | Constant − Ordinary | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Old ball | Constant − Decay | +0.00 | +0.00 | unresolved | unresolved | 5/5 |
| Old ball | Slow − Before | -81.68 | -88.11 | behind | behind | 5/5 |
| New food | Decay − Ordinary | -3.76 | -2.44 | unresolved | unresolved | 5/5 |
| New food | Constant − Ordinary | -2.49 | -1.81 | unresolved | unresolved | 5/5 |
| New food | Constant − Decay | +1.27 | +0.63 | unresolved | unresolved | 5/5 |
| New food | Slow − Before | +1.27 | +1.56 | unresolved | unresolved | 5/5 |

| Target | Model | Missing | Centre | Secondary hit | Secondary missing | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Old ball | Before | 6.44 | — | 96.58 | 0.93 | 7.41 |
| Old ball | Ordinary | 100.00 | — | 0.00 | 100.00 | 26.69 |
| Old ball | Decay | 100.00 | — | 0.00 | 100.00 | 24.32 |
| Old ball | Constant | 100.00 | — | 0.00 | 100.00 | 25.33 |
| Old ball | Slow | 100.00 | — | 0.00 | 100.00 | 24.68 |
| New food | Before | 99.85 | 0.00 | 0.32 | 85.33 | 37.96 |
| New food | Ordinary | 26.12 | 6.91 | 14.01 | 14.33 | 28.28 |
| New food | Decay | 39.21 | 3.88 | 5.98 | 28.12 | 27.65 |
| New food | Constant | 32.74 | 4.93 | 7.67 | 22.78 | 28.28 |
| New food | Slow | 80.71 | 1.27 | 0.29 | 71.58 | 29.22 |

## Discs first, then Breakout

The split briefly helped with old food at +16. After 2k ticks, Decay scored 11.84% and Constant 10.64%, compared with 3.61% for Ordinary. By 5k those numbers were 1.05%, 0.90% and 0.00%. The five-save comparison favoured both split methods on old food at +8, but the endpoint comparison was unresolved even there. Decay retained the +8 lead in all five omissions. Constant retained it in four, losing it when we omitted 2k. Constant's slow-only +16 food score fell from 34.55% at 2k to 0.46% at 20k.

Constant improved new ball tracking relative to Decay on both seeds. It still trailed Ordinary by 37.12 and 31.88 percentage points at +16. The deficits appeared at +8 and +32 as well. Missing balls explain much of the difference in the forecasts. At +16 Ordinary missed the detection entirely 11.64% of the time, compared with 76.93% for Decay and 48.61% for Constant. Whole-frame RMSE differed by less than one grey level among these models. The paddle remained much easier to predict.

![Both seeds lost food tracking as they learned Breakout. Ordinary learned the ball task fastest.](images/discs_first.png)

| Target | Model | +8 | +16 | +32 | +64 | +100 | Five-save +16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Old food | Before | 75.98 | 34.23 | 5.62 | 0.66 | 0.66 | 34.23 |
| Old food | Ordinary | 0.02 | 0.00 | 0.00 | 0.02 | 0.00 | 0.72 |
| Old food | Decay | 3.05 | 0.10 | 0.00 | 0.00 | 0.00 | 2.67 |
| Old food | Constant | 0.27 | 0.07 | 0.00 | 0.02 | 0.00 | 2.33 |
| Old food | Slow | 8.28 | 0.46 | 0.00 | 0.02 | 0.00 | 17.83 |
| New ball | Before | 0.00 | 0.00 | 0.30 | 0.15 | 0.60 | 0.00 |
| New ball | Ordinary | 82.05 | 63.95 | 33.29 | 11.74 | 4.95 | 37.62 |
| New ball | Decay | 21.00 | 10.20 | 3.73 | 0.50 | 0.40 | 8.39 |
| New ball | Constant | 47.65 | 29.45 | 12.78 | 2.96 | 1.60 | 17.04 |
| New ball | Slow | 7.16 | 3.12 | 0.50 | 0.15 | 0.05 | 0.72 |

| Target | Difference at +16 | Seed 1 | Seed 2 | 20k | Five saves | Stable |
| --- | --- | --- | --- | --- | --- | --- |
| Old food | Decay − Ordinary | +0.15 | +0.05 | unresolved | unresolved | 5/5 |
| Old food | Constant − Ordinary | +0.15 | +0.00 | unresolved | unresolved | 5/5 |
| Old food | Constant − Decay | +0.00 | -0.05 | unresolved | unresolved | 5/5 |
| Old food | Slow − Before | -33.59 | -33.94 | behind | behind | 5/5 |
| New ball | Decay − Ordinary | -52.86 | -54.64 | behind | behind | 5/5 |
| New ball | Constant − Ordinary | -37.12 | -31.88 | behind | behind | 5/5 |
| New ball | Constant − Decay | +15.74 | +22.76 | ahead | ahead | 5/5 |
| New ball | Slow − Before | +3.07 | +3.17 | unresolved | unresolved | 5/5 |

| Target | Model | Missing | Centre | Secondary hit | Secondary missing | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Old food | Before | 3.27 | 34.72 | 53.59 | 2.00 | 21.30 |
| Old food | Ordinary | 99.66 | 0.00 | 0.32 | 85.86 | 37.54 |
| Old food | Decay | 97.22 | 0.07 | 0.78 | 77.12 | 35.22 |
| Old food | Constant | 99.00 | 0.12 | 0.39 | 81.88 | 36.46 |
| Old food | Slow | 93.12 | 0.37 | 0.95 | 75.22 | 33.08 |
| New ball | Before | 99.26 | — | 0.00 | 100.00 | 26.35 |
| New ball | Ordinary | 11.64 | — | 95.46 | 1.37 | 8.67 |
| New ball | Decay | 76.93 | — | 88.87 | 1.66 | 9.33 |
| New ball | Constant | 48.61 | — | 92.97 | 1.27 | 8.99 |
| New ball | Slow | 92.72 | — | 89.84 | 2.69 | 9.52 |

## Cost and checks

The 12 continuations used 240,000 new ticks and 239,628 updates. Training took 58 minutes 52 seconds elapsed with two concurrent runs, followed by completion of the CPU scoring queue. Times below are the logged training seconds for seeds 1 / 2. Fast norm is the final Euclidean norm of F. Slow change is the norm of the difference from S at the switch. The model uses float32 parameters with float64 accumulators for S and F. These simultaneous jobs give a cost for the batch. They do not isolate the speed of each method.

| First world | Model | Seconds | Fast norm | Slow change |
| --- | --- | --- | --- | --- |
| Breakout | Ordinary | 528.2 / 525.0 | — | — |
| Breakout | Decay | 561.8 / 556.6 | 35.8 / 35.7 | 0.0 / 0.0 |
| Breakout | Constant | 633.0 / 633.5 | 20.5 / 20.3 | 40.2 / 40.6 |
| Discs | Ordinary | 566.1 / 575.7 | — | — |
| Discs | Decay | 581.6 / 565.5 | 25.6 / 25.5 | 0.0 / 0.0 |
| Discs | Constant | 628.3 / 631.4 | 15.0 / 15.1 | 27.1 / 26.7 |

We matched all four switch hashes, starting tensors and optimizer step counts. Rebuilding the simulator frames and replay draws independently reproduced their hashes for all 12 runs. Both optimizers reached step 139,938. The initial moments can be reconstructed from the archived switches and restore code. We have no separate GPU dump between restoring and taking the first step. The final split components recombined exactly after conversion to float32 and all saved Decay slow models matched their switches. CPU tests checked exact resumption, Ordinary parity against the previous implementation and the effect of transfer with decay disabled.

A second calculation from the raw detections verified 672 records, 126 paired comparisons, their endpoints, 630 checkpoint omissions and the extension decision. We repeated inference on four of the 672 records, one from each open recording and one each for Ordinary, Decay, Constant and Slow. All saved arrays matched. The remaining records were recounted without repeating inference.

## Next

First test whether the model can **choose when to use the fast changes**. Use the saved checkpoints to compare the slow and combined predictors on the preceding real observations, then use the better predictor for the upcoming forecast. The choice must use only errors already observable at the forecast start, with no world label or future targets. Compare with always using either predictor and measure both retention and new learning. This needs no new training.

A separate experiment could use the same past evidence to vary the transfer rate during training, with constant and shuffled timing controls. This pilot used one decay time and one nonzero transfer rate. It does not answer whether selective consolidation, reward or a small amount of replay would help this split model, or how quickly the model would recover on returning to a familiar world.

## Reproduction

Run inside `visual-motor-agent/00190-fast-consolidation` with the project environments and a fresh absolute output directory. `PREVIOUS` defaults to `~/data/research/visual-motor-agent/exp_00187` and supplies the four prefix folders `Court_s1` through `Discs_s2`. Each needs `switch.pt`, `switch.sha256`, `info.json` and `streams.json`. The saved first-world images are unnecessary. `MIXED` defaults to the sibling `exp_00170` and supplies the open `Mixed_s1_140000` exam records for checking recording identity and target eligibility.

```sh
export OUT="$HOME/data/research/visual-motor-agent/recheck_00190"
make test
make -j2 CARD=0 train
make -j4 score
make tables
make check
make media
```

We ran two jobs concurrently on one RTX 3090, with `make -j4 FOLLOW=1 score` on the CPU in parallel. The commands above score after training. Individual targets include `Court_Constant_s1` and `score_Court_Slow_s1`. Use `TORCH` and `PYTHON` for alternative absolute paths to the CUDA and CPU interpreters. We used Python 3.12.3, PyTorch 2.14.1 (CUDA 13.0 for training), NumPy 2.5.4, Pillow 13.0.0, Matplotlib 3.11.2 and imageio-ffmpeg 0.6.0.

The archive lives under `~/data/research/visual-motor-agent/exp_00190/`. Each run saves scoring checkpoints including tick zero, plus `training.pt` for continuation with optimizers, random states and any split components. The [scorer](../dev/consolidation_eval.py) writes raw records in `exams/`, detailed scores in `worlds.npz` and `tables.md`, and paired decisions in `decisions.json`. [Training checks](../dev/consolidation_training_check.py) and [independent score checks](../dev/consolidation_check.py) run under `make check`. The frozen source and its hashes are in `src/`.

The [media script](../dev/consolidation_media.py) writes both charts under `images/` and four side-by-side videos under `videos/`. The files are `court_first_court.mp4`, `court_first_discs.mp4`, `discs_first_discs.mp4` and `discs_first_court.mp4`. The first word names the world learned first. The last names the world shown. Each clip shows the same four starts from recording 3001 across the switch model and four 20k views, with seed 1 above seed 2.
