# vm-00198 · Switching the trainable half at every update

**Complete · 2026-12-18.** Source `exp/vm-00198` · [Task 00213](../tasks/00213-alternating-mask.md) · [Makefile](Makefile) · [Training](../dev/fixed_mask.py) · [Scoring](../dev/fixed_mask_eval.py)

**Alternating halves failed even on the world just practiced.** At +16, ball accuracy immediately after Breakout averaged 0.02% against 77.24% for ordinary training. Food accuracy immediately after Discs averaged 0.15% against 21.29%. Both deficits appeared in both training seeds. We found no retention gain.

This is the independent control for [the world-linked split](../00197-fixed-mask/README.md). We asked whether giving every weight a break every other update might by itself help a single predictor remember the other world. Alternating uses A on odd optimizer steps and B on even steps, counting from one without resetting at a world switch. Each half sees 59,985 updates from one world and 59,984 from the other. This experiment ran in its own process with its own model and optimizer states. Its comparison uses only Ordinary.

![After every sampled block, both seeds of Alternating are near zero on balls and food. Ordinary predicts the most recently visited world much better.](images/masks.png)

## Accuracy and retention

Entries are percentages within two pixels. Ball after Discs and food after Breakout measure retention. The primary horizon is +16.

| Training | Horizon | Ball after Breakout | Ball after Discs | Food after Discs | Food after Breakout |
|---|---:|---:|---:|---:|---:|
| Ordinary | +8 | 87.89 | 0.65 | 64.11 | 32.28 |
| Alternating | +8 | 0.00 | 0.00 | 2.51 | 0.90 |
| Ordinary | +16 | 77.24 | 0.08 | 21.29 | 7.83 |
| Alternating | +16 | 0.02 | 0.07 | 0.15 | 0.02 |
| Ordinary | +32 | 47.22 | 0.02 | 2.76 | 0.87 |
| Alternating | +32 | 0.38 | 0.43 | 0.03 | 0.00 |

A pass required a retention lead on at least one target with no detected deficit on any of the four +16 measures. Neither retention comparison cleared the threshold in either direction. Both recent skills fell behind on all four recordings. The deficits held in the final pair alone and in all three checks that omitted one cycle.

- After Discs, Ordinary and Alternating were both near zero on the ball. This leaves little room to detect further damage.
- After Breakout, food accuracy fell by 12.76 points in seed 1 and 2.85 points in seed 2. Only two recordings met the deficit rule on both seeds. Omitting the 160k pair or using only the final pair gave a deficit on all four.
- At +8, Alternating fell behind on both recent skills and on food after Breakout. At +32 only ball after Breakout cleared the deficit threshold.

**Missing objects accounted for much of the failure.** The detector looks for a positive match within eight pixels per axis of the target. At +16 after training on the relevant world, the detector missed 98.81% of balls and 91.19% of food targets, versus 10.30% and 7.28% for Ordinary. After the other world it missed 98.68% of balls and 98.06% of food targets. The alternate food centre measure gave 0.13% accuracy after Discs and 0.01% after Breakout, with the same +16 decisions. It detected no food in seed 2, so the two-seed mean of median painted areas is undefined.

## What failed in the two runs?

After seeing two checkpoint pairs for seed 1, we added a [diagnostic](../dev/fixed_mask_reconstruction.py) on recording 1001. We replayed the final pair of forecasts in both seeds and verified the saved scores. We then showed the model the true four-frame clip ending at +16 and checked its reconstruction of the final frame. This second pass sees the target and has no part in the forecast decisions.

- **Seed 1** produced 256 distinct history codes and 256 distinct +16 images from 256 histories in each world at each checkpoint. At each checkpoint none of the 252 balls was within two pixels in either forecasts or reconstructions. After Discs, it reconstructed 493 of 512 food targets within two pixels but forecast zero correctly. Generating different images for different inputs was insufficient for accurate forecasts.
- **Seed 2** mapped 256 distinct Breakout histories to a single history code at each checkpoint. On Discs, it produced 229 distinct codes at each checkpoint, but only three distinct +16 forecast images at 238k and one at 240k. Neither world yielded any correct ball or food forecasts or reconstructions in this check.

The two runs reached similar scores through visibly different behavior. These observations cannot tell us which component caused the losses.

## Next

I would drop this schedule as a candidate for shared memory. This is a two-seed pilot with one partition, and the starting world changes with the seed. Compared with Ordinary, the schedule changes both the number and selection of updates per weight.

## What was held fixed

[Eight](../dev/latent_wm.py) learns from 64×64 grayscale clips. It encodes 24 observed frames in six groups of four, predicts the next eight in latent space and decodes them. It uses its predicted codes to continue out to +32. Neither the world label nor a mask enters a forecast. The full 4,113,348 scalar parameters participate every time.

The [trainer](../dev/fixed_mask.py) uses one random permutation from NumPy seed 211 in named parameter order, including biases and normalization terms. A and B each cover exactly 2,056,674 scalars. Both seeds and both masked experiments use the same bits (SHA-256 `e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657`). Gradients run through the whole model. Only the selected coordinates take an AdamW step at 0.0003 with zero weight decay. Each half has its own moments and step count. No weight averaging, fast decay or reward signal changes the model.

Each training run alternates worlds every 2,000 ticks for 240,000 ticks. Seed 1 starts in Breakout and seed 2 in Discs. Each world pauses while the other plays. After the first 31 observations in a world, every tick trains on the latest 32 frames and seven windows drawn uniformly from that world's history. There are 239,938 optimizer steps per run. The mask gives each scalar 119,969 updates. Ordinary updates each scalar on all 239,938 steps.

We reused [vm-00193 Short Live](../00193-cadence/README.md) for Ordinary. The initialization, frame hashes, replay draws, update order and model configuration match within seed. A [CUDA check](../dev/fixed_mask_parity.py) matched 36 masked steps to full AdamW candidate steps, including switches and a reload. Enabling all coordinates reproduced nine ordinary steps exactly. At each visit the trainer checked inactivity on the first update and checked both halves, moments and clocks at the boundary. Both halves receive updates during every visit. The boundary hashes alone cannot check the inactive half on each individual step.

## How to read the scores

The [scorer](../dev/fixed_mask_eval.py) uses checkpoints at 158k and 160k, 198k and 200k, 238k and 240k. The first checkpoint of each pair has one extra visit to the starting world. Exposure is balanced at the second. Grouping by the last world puts different ticks together across seeds. All methods have matching exposure within a seed.

Each checkpoint forecasts both worlds with learning off. Each open recording (1001, 3001, 3002 and 3003) has 256 fixed starts per world. A hit requires a fully visible active target within two pixels at +16. Missed detections count as failures. We average the three cycles and four recordings equally within each seed. A lead requires at least three percentage points on **both seeds in at least three of the same four recordings**. We reverse the comparison for a deficit. Other gaps remain unresolved, which does not establish equality.

The [training audit](../dev/fixed_mask_check.py) rebuilds the partition and checks the entire update log, each boundary and all six checkpoints per run. The [independent recount](../dev/fixed_mask_recount.py) starts from the saved detections. It rechecks 192 forecast records, 18 comparisons, their endpoints and 54 comparisons omitting one cycle at a time.

## Video

`~/data/research/visual-motor-agent/exp_00198/videos/masks.mp4` shows eight fixed starts on recording 1001 with training seed 1. Each scene compares the same history after Breakout (top, 238k) and after Discs (bottom, 240k). The [movie script](../dev/fixed_mask_media.py) repeats vm-00193's examples and checks the image errors against the saved scores. It pauses at +16. Outlines mark the real locations.

## How to reproduce

Use a fresh local output directory. From this experiment folder run each command in order. The [Makefile](Makefile) uses the [shared targets](../dev/fixed_mask.mk) and the CPU and CUDA environments in the [topic guide](../CLAUDE.md).

```sh
export OUT=$(mktemp -d /tmp/vm198.XXXXXXXX)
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
        ./venv/bin/python -B fixed_mask_reconstruction.py --arm Alternating --seed "$seed" \
        --out "$OUT") > "$OUT/reconstruction_s$seed.jsonl"
done
```

The defaults under `~/data/research/visual-motor-agent/` use `exp_00193` for the training streams and Ordinary results and `exp_00170` for recording fingerprints. Set `ORDINARY` and `MIXED` for local copies and pass the corresponding `--ordinary` and `--mixed` paths to the diagnostic. CPU scoring can follow checkpoints with `make FOLLOW=1 score` once training has started. Keep four threads for exact replay.

The archive `exp_00198/` contains the mask, dense checkpoints, final optimizer states, event and boundary logs, forecast records, `worlds.npz`, `decisions.json`, `tables.md`, `reconstruction/`, snapshots of the code, checksums, and the [comparison video](#video). The final exam on recording 2001 stayed closed.
