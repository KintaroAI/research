# vm-00197 · One fixed half of the weights per world

**Complete · 2026-12-18.** Source `exp/vm-00197` · [Task 00211](../tasks/00211-fixed-mask.md) · [Makefile](Makefile) · [Training](../dev/fixed_mask.py) · [Scoring](../dev/fixed_mask_eval.py)

**The split preserved the weights assigned to each world, but the predictor still forgot.** After a Discs visit it missed every eligible ball 16 frames ahead in both training seeds. After Breakout it located 0.71% of food targets within two pixels, compared with 7.83% for Ordinary. Even immediately after Breakout, ball accuracy fell from 77.24% with Ordinary to 40.66% with the split.

Breakout always updated half A and Discs always updated half B. Both worlds used the entire network for every prediction. The hypothesis was that keeping A intact during Discs would preserve Breakout skill, and vice versa. Both halves contribute to the same computations, so changes to B can still affect the prediction on Breakout. We checked that the idle half, including its optimizer state, stayed bitwise unchanged on all 240 visits across the two runs.

## Results at +16

Percentages show how often the predicted target was within two pixels. Each entry averages two training seeds, three checkpoint pairs and four recordings. The two middle columns measure retention after a 2,000-tick visit to the other world.

| Training | Ball after Breakout | Ball after Discs | Food after Breakout | Food after Discs |
|---|---:|---:|---:|---:|
| Ordinary, update all weights | 77.24 | 0.08 | 7.83 | 21.29 |
| **Split, fixed half per world** | **40.66** | **0.00** | **0.71** | **20.97** |
| Alternating, change half every update | 0.02 | 0.07 | 0.02 | 0.15 |

[Alternating](../00198-alternating-mask/README.md) ran separately in parallel. It used the identical partition, model size and number of updates per scalar. It switched halves at every optimizer step, independent of the world. Split learned both recently practiced skills better than Alternating. The comparison also changes switch frequency, so it cannot isolate the contribution of world information.

![Both training seeds retained zero ball accuracy after Discs with the fixed split. The lower bands show all three checkpoint pairs.](images/masks.png)

## Did the split help?

The plan required a lead over both controls on the same retention measure and no detected deficit on any primary measure. **Neither retention measure passed.** Leaving out any one pair or using the final pair alone left the overall decision unchanged.

- **Ball after Discs.** The detector found no ball in any of the 6,060 eligible forecasts with Split. The same starts repeat across models and checkpoints. Both controls were near zero, so a deficit here would be hard to detect.
- **Food after Breakout.** Split scored lower than Ordinary in all eight seed and recording combinations. The gaps averaged −11.88 percentage points in seed 1 and −2.36 in seed 2. The second seed fell short of the three-point rule, so the comparison remained unresolved. Dropping the earliest pair or using only the final pair gave a deficit. Split had no qualifying lead over Alternating.
- **Ball after Breakout.** Split trailed Ordinary by 41.09 and 32.08 points in the two seeds. This deficit persisted in the final pair, in every two-pair check and at +8 and +32.
- **Food after Discs.** The differences from Ordinary were −1.64 and +1.01 points. The comparison was unresolved.

### Shorter and longer forecasts

| Training | Horizon | Ball after Breakout | Ball after Discs | Food after Breakout | Food after Discs |
|---|---:|---:|---:|---:|---:|
| Ordinary | +8 | 87.89 | 0.65 | 32.28 | 64.11 |
| Split | +8 | 45.51 | 0.05 | 4.92 | 61.91 |
| Alternating | +8 | 0.00 | 0.00 | 0.90 | 2.51 |
| Ordinary | +32 | 47.22 | 0.02 | 0.87 | 2.76 |
| Split | +32 | 25.06 | 0.00 | 0.04 | 2.66 |
| Alternating | +32 | 0.38 | 0.43 | 0.00 | 0.03 |

At +8, retained food with Split led Alternating but trailed Ordinary. The lead disappeared when omitting the middle or final pair. At +32 both retention comparisons against both controls were unresolved.

### Did the detector see the objects?

A missing detection means the detector found no positive match within eight pixels per axis of the true position. At +16 Split missed 51.73% of balls immediately after Breakout and 100% after Discs. Ordinary missed 10.30% and 99.82%. Split missed 9.64% of food after Discs and 93.07% after Breakout. Ordinary missed 7.28% and 46.91%.

Using the alternate food centre detector, Split scored 20.46% after Discs and 0.68% after Breakout, compared with 20.94% and 7.62% for Ordinary. The three-cycle food decisions held. Using this detector, dropping the earliest pair left the comparison for food after Breakout unresolved against Ordinary. The final pair alone still gave a deficit. Among detections, the mean of median painted areas relative to true food area was 0.92 and 0.84 for Split, versus 0.98 and 0.78 for Ordinary. The area calculation excludes missing food.

## Could the model reconstruct the target if shown the answer?

After seeing the first two pairs for seed 1, we added a [diagnostic](../dev/fixed_mask_reconstruction.py) on recording 1001 only, using the final pair for both seeds. We first replayed and checked the forecasts, then separately encoded and decoded the true frames at +13 through +16. The table shows the percentage of +16 targets found within two pixels. Reconstruction sees the answer. It never enters the forecast scores or decision.

| Model and task | Seed | Ball after Breakout | Ball after Discs | Food after Breakout | Food after Discs |
|---|---:|---:|---:|---:|---:|
| Ordinary reconstruction | 1 | 98.81 | 57.94 | 99.80 | 100.00 |
| Split reconstruction | 1 | 65.87 | 47.22 | 60.16 | 100.00 |
| Split forecast | 1 | 46.03 | 0.00 | 1.37 | 21.29 |
| Ordinary reconstruction | 2 | 98.41 | 46.43 | 98.83 | 100.00 |
| Split reconstruction | 2 | 85.32 | 64.68 | 60.94 | 100.00 |
| Split forecast | 2 | 48.81 | 0.00 | 0.20 | 22.85 |

After Discs, the split model could reconstruct 119 of 252 balls in seed 1 and 163 of 252 in seed 2, yet predicted none. After Breakout, its food reconstructions also suffered relative to Ordinary. Each set of 256 histories still produced 256 distinct codes and forecast images. Distinct images can omit the target. This check cannot separate errors in the encoder, transformer, decoder and detector.

## What I would try next

I would keep [frequent returns with averaging](../00196-returns/README.md) as the reference for a shared predictor. This pilot tested one random partition, two seeds and two starting orders tied to seed. It gives little reason to automate the selection of a trainable half. A different question is whether protecting the computation itself would help. A follow-up could compare the same learning masks with and without a world-specific path at prediction time, counting the cost of needing the world label. That would change the full-model inference requirement tested here.

## What was held fixed

[Eight](../dev/latent_wm.py) learns from 64×64 grayscale clips. It encodes 24 observed frames in six groups of four, predicts the next eight in latent space and decodes them. It uses its predicted codes to continue out to +32. Neither the world label nor a mask enters a forecast. The full 4,113,348 scalar parameters participate every time.

The [trainer](../dev/fixed_mask.py) uses one random permutation from NumPy seed 211 in named parameter order, including biases and normalization terms. A and B each cover exactly 2,056,674 scalars. Both seeds and both masked experiments use the same bits (SHA-256 `e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657`). Gradients run through the whole model. Only the selected coordinates take an AdamW step at 0.0003 with zero weight decay. Each half has its own moments and step count. No weight averaging, fast decay or reward signal changes the model.

Each training run alternates worlds every 2,000 ticks for 240,000 ticks. Seed 1 starts in Breakout and seed 2 in Discs. Each world pauses while the other plays. After the first 31 observations in a world, every tick trains on the latest 32 frames and seven windows drawn uniformly from that world's history. There are 239,938 optimizer steps per run. The mask gives each scalar 119,969 updates. Ordinary updates each scalar on all 239,938 steps.

We reused [vm-00193 Short Live](../00193-cadence/README.md) for Ordinary. The initialization, frame hashes, replay draws, update order and model configuration match within seed. A [CUDA check](../dev/fixed_mask_parity.py) matched 36 masked steps to full AdamW candidate steps, including switches and a reload. Enabling all coordinates reproduced nine ordinary steps exactly. At each visit the trainer checked inactivity on the first update and checked both halves, moments and clocks at the boundary. The inactive half also matched byte for byte across each complete visit, including the optimizer state.

## How to read the scores

The [scorer](../dev/fixed_mask_eval.py) uses checkpoints at 158k and 160k, 198k and 200k, 238k and 240k. The first checkpoint of each pair has one extra visit to the starting world. Exposure is balanced at the second. Grouping by the last world puts different ticks together across seeds. All methods have matching exposure within a seed.

Each checkpoint forecasts both worlds with learning off. Each open recording (1001, 3001, 3002 and 3003) has 256 fixed starts per world. A hit requires a fully visible active target within two pixels at +16. Missed detections count as failures. We average the three cycles and four recordings equally within each seed. A lead requires at least three percentage points on **both seeds in at least three of the same four recordings**. We reverse the comparison for a deficit. Other gaps remain unresolved, which does not establish equality.

The [training audit](../dev/fixed_mask_check.py) rebuilds the partition and checks the entire update log, each boundary and all six checkpoints per run. The [independent recount](../dev/fixed_mask_recount.py) starts from the saved detections. It rechecks 288 forecast records, 36 comparisons, their endpoints and 108 comparisons omitting one cycle at a time.

## Video

`~/data/research/visual-motor-agent/exp_00197/videos/masks.mp4` shows eight fixed starts on recording 1001 with training seed 1. Each scene compares the same history after Breakout (top, 238k) and after Discs (bottom, 240k). The [movie script](../dev/fixed_mask_media.py) repeats vm-00193's examples and checks the image errors against the saved scores. It pauses at +16. Outlines mark the real locations.

## How to reproduce

Use a fresh local output directory. From this experiment folder run each command in order. The [Makefile](Makefile) uses the [shared targets](../dev/fixed_mask.mk) and the CPU and CUDA environments in the [topic guide](../CLAUDE.md).

```sh
export OUT=$(mktemp -d /tmp/vm197.XXXXXXXX)
make test
make prepare
make CARD=0 parity
make CARD=0 train
make THREADS=4 score
make tables
make check
make THREADS=4 media
for seed in 1 2
do
    (cd ../dev && CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
        ./venv/bin/python -B fixed_mask_reconstruction.py --arm Split --seed "$seed" \
        --out "$OUT") > "$OUT/reconstruction_s$seed.jsonl"
done
```

The defaults under `~/data/research/visual-motor-agent/` use `exp_00193` for the training streams and Ordinary results and `exp_00170` for recording fingerprints. Use `OTHER` to point to the separate [vm-00198](../00198-alternating-mask/README.md) results for tables, checks and video. This defaults to `exp_00198`. Set `ORDINARY` and `MIXED` for local copies and pass the corresponding `--ordinary` and `--mixed` paths to the diagnostic. CPU scoring can follow checkpoints with `make FOLLOW=1 score` once training has started. Keep four threads for exact replay.

The archive `exp_00197/` contains the mask, dense checkpoints, final optimizer states, event and boundary logs, forecast records, `worlds.npz`, `decisions.json`, `tables.md`, `reconstruction/`, snapshots of the code, checksums, and the [comparison video](#video). The final exam on recording 2001 stayed closed.
