# vm-00199 · Using the same half for learning and prediction

**Complete · 2026-12-19.** Source `exp/vm-00199` · [Task 00214](../tasks/00214-routed-mask.md) · [Makefile](Makefile) · [Training](../dev/fixed_mask.py) · [Scoring](../dev/fixed_mask_eval.py)

**Both skills survived the switch.** With a fixed random half of the weights per world, the model located 79.35% of balls after training on Discs and 29.58% of food targets after training on Breakout. The earlier learning-only split retained 0% and 0.71%. At matched exposure, all recorded measurements for the idle world stayed identical.

**The caller must know the world.** Breakout always uses half A and Discs always uses half B. That gives two independent predictors in one parameter budget. Protecting them from each other's updates is a consequence of the design. The useful result is that each random half learned enough to pass the accuracy test.

## Forecast accuracy at +16

Percentages are targets within two pixels, averaged equally across two training seeds, three late cycles and four recordings. The middle two score columns measure retention. The outer columns measure performance immediately after practicing the corresponding skill.

| Training and inference | Ball after Breakout | Ball after Discs | Food after Breakout | Food after Discs |
|---|---:|---:|---:|---:|
| Ordinary, all weights | 77.24 | 0.08 | 7.83 | 21.29 |
| Split, only learning masked | 40.66 | 0.00 | 0.71 | 20.97 |
| **Routed, learning and prediction masked** | **79.54** | **79.35** | **29.58** | **29.18** |

![Breakout ball and food accuracy by training seed and checkpoint pair. Routed maintains both skills after training on the other world.](images/masks.png)

The plan required a lead over both controls on the same retention measure, with no detected deficit on any of the four primary measures. Routed passed for **both** retention measures. The decision held when we dropped each cycle in turn and when we kept only the final pair. That final pair gave 84.40% retained balls and 31.86% retained food.

- **Retention.** Routed led both controls in all four recordings on both seeds. Against Ordinary the improvement was 77.49 and 81.05 percentage points on balls, and 16.50 and 27.00 points on food, in seed order.
- **After Breakout.** Recent ball accuracy beat Split. The comparison with Ordinary remained unresolved. Routed trailed by 3.66 points on seed 1 and led by 8.25 points on seed 2. The largest early shortfall in seed 1 was at the 160k pair, 66.53% against 78.71%. At the final pair the same seed reached 84.06% against 83.26%.
- **After Discs.** Recent food accuracy led both controls. Against Ordinary the improvements were 6.43 and 9.36 points.

## Did the other world change during a visit?

The masks isolate the two computations by construction. The implementation passed three checks.

1. The [GPU test](../dev/fixed_mask_parity.py) compared the packed training path with two independently masked models. All 36 updates, active moments and probe forecasts agreed exactly through switches, graph replay and a checkpoint reload.
2. Before training and after each 2,000-tick visit, both paths forecast 16 frames from the same fixed synthetic input. The idle path's output bytes, weights, moments and optimizer clock were unchanged across all 240 visits.
3. We compared the first world in each pair immediately before and after the intervening visit. This was Breakout for seed 1 and Discs for seed 2. All 101 model tensors matched in each of the six comparisons. All saved measurements matched exactly for all 24 pairs of recording files, including the image errors at +8, +16 and +32.

Why can the averages for recent and retained skill differ? The second world in each pair has 2,000 fewer observations at the first checkpoint. For that world the two scores include a training interval on the target itself. Only the first world in a pair gives a direct before-and-after comparison with its training exposure held fixed.

## Other horizons and detector checks

| Training | Horizon | Ball after Breakout | Ball after Discs | Food after Breakout | Food after Discs |
|---|---:|---:|---:|---:|---:|
| Ordinary | +8 | 87.89 | 0.65 | 32.28 | 64.11 |
| Split | +8 | 45.51 | 0.05 | 4.92 | 61.91 |
| Routed | +8 | 86.91 | 86.50 | 71.22 | 71.02 |
| Ordinary | +32 | 47.22 | 0.02 | 0.87 | 2.76 |
| Split | +32 | 25.06 | 0.00 | 0.04 | 2.66 |
| Routed | +32 | 55.84 | 53.58 | 4.44 | 4.27 |

The two retention leads held at +8. At +32, retained ball accuracy still led both controls. Retained food led Split but cleared the margin against Ordinary on only two of the four recordings. Forecasting food that far ahead remains difficult.

A missing detection means the detector found no positive match within eight pixels per axis of the true position. At +16, Routed missed 14.00% of balls after Discs and 4.58% of food after Breakout. Ordinary missed 99.82% and 46.91%. Immediately after Breakout, Routed missed more balls than Ordinary (13.85% versus 10.30%), even though it averaged slightly more hits within two pixels.

The alternate food centre detector gave Routed 29.35% after Breakout and 29.02% after Discs, with the same primary food decisions. The mean of per-recording median painted area relative to true area among detected food targets was 1.00 and 0.99 in that order. Ordinary yielded 0.78 and 0.98, and Split yielded 0.84 and 0.92.

### Could each path reconstruct the target?

The [reconstruction check](../dev/fixed_mask_reconstruction.py) used only recording 1001 at 238k and 240k. After checking the original forecasts against the archive, we separately gave each model the true four frames from +13 to +16 and measured the last reconstructed frame. These numbers never enter the forecast decision.

After Discs, Routed reconstructed 248 of 252 balls in seed 1 and 250 of 252 in seed 2. Its actual forecasts placed 216 and 213 within two pixels. After Breakout, Routed reconstructed all 512 food targets in each seed but forecast only 176 correctly in each. The model can reproduce the food when shown the answer, and predicting its position remains harder. This check cannot isolate the source of forecast errors.

## What each world could use

[Eight](../dev/latent_wm.py) encodes the latest 24 frames as six four-frame clips. A transformer predicts the next eight frames in latent space. It feeds its predicted codes back to continue to +32, with one prediction pass per block. The decoder turns those codes into 64×64 grayscale frames. Forecasts use deterministic `mode` decoding with unrounded codes.

We reused the [vm-00197](../00197-fixed-mask/README.md) random partition (NumPy seed 211, SHA-256 `e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657`). It divides all 4,113,348 trainable scalars in half across the encoder, transformer and decoder, including biases and normalization parameters.

| Condition | Learning in Breakout / Discs | Prediction in Breakout / Discs | Needs world at prediction time |
|---|---|---|---|
| Ordinary, [vm-00193 Short Live](../00193-cadence/README.md) | All / All | All / All | No |
| Split, [vm-00197](../00197-fixed-mask/README.md) | A / B | All / All | No |
| Routed, this experiment | A / B | A / B | Yes |

We trained Routed from scratch with the active parameters at their original values, without rescaling. The [trainer](../dev/fixed_mask.py) stores both halves and loads one into a zero-filled buffer for all computation in the chosen world. This includes encoding targets during training. There is no direct weight sharing between the two paths. Dense PyTorch operations still process the full shapes. We did not measure potential compute savings.

Each of the two runs lasted 240,000 ticks, alternating worlds every 2,000 ticks. Seed 1 started in Breakout and seed 2 in Discs. Worlds pause between visits. After 31 warmup frames in each stream, the model trains once per tick on the newest 32-frame window and seven past or current windows drawn uniformly in that stream. AdamW uses a learning rate of 0.0003, zero weight decay and separate moments and clocks for the halves. Each half received 119,969 updates. The [training audit](../dev/fixed_mask_check.py) checks the initialization, frame and replay hashes, settings and update sequence against both archives.

## Reading the comparisons

The [evaluation](../dev/fixed_mask_eval.py) gives the model the world being **tested**, regardless of which world trained last. No learning takes place on the recordings. We score both worlds at 158k and 160k, 198k and 200k, 238k and 240k. The first checkpoint in each pair has one extra visit to the starting world. The second has equal exposure. The comparisons between methods always match exposure within a seed.

Each of the four open recordings per world (1001 and 3001–3003) provides 256 fixed starts. A hit requires a fully visible active target found within two pixels. A missing detection counts as a failure. The primary horizon is +16. We average the three cycles equally within each seed and recording. A lead requires at least three percentage points on both seeds in at least three common recordings. Reverse the rule for a deficit. An unresolved gap does not establish equal ability. The [independent recount](../dev/fixed_mask_recount.py) starts from 288 forecast records and checks all 36 paired comparisons, endpoints and 108 omissions.

## What the result means

The learning-only split and Routed used the same trainable scalars, update counts and examples. Giving each world a separate forward path preserved its predictions and changed what it learned. We changed the forward pass during both training and evaluation. These results do not establish that applying a mask to an already trained Split checkpoint would recover its skills.

Routed is a useful reference when the world is known. It does not test learning a selector, transferring knowledge across worlds or scaling to many tasks. We tried one random partition with two seeds, and seed and starting order vary together. There is also a stronger result under a different schedule. [vm-00196](../00196-returns/README.md) reported 90.59% retained balls and 37.33% retained food with 250-tick visits and a weight average. That setup changed both the visit length and the averaging rule and is outside this paired test.

**Next.** On a continuous stream with hidden switches, let both frozen paths forecast from recent observations. Select a path using only errors on frames that have already arrived. Compare with the known-world choice on accuracy and delay after switches. Measure the cost of evaluating both paths before using the selector to choose which weights to train.

## Video

`~/data/research/visual-motor-agent/exp_00199/videos/masks.mp4` shows the true frames and the three methods on the same eight examples from recording 1001 as vm-00197. The [movie script](../dev/fixed_mask_media.py) checks the image errors against the scored batches. Outlines show the true locations. The movie pauses at +16.

The top row follows Breakout at 238k and the bottom follows Discs at 240k, both from seed 1. Watch the Routed column during the ball examples. The two rows use exactly the same Breakout weights. For the food examples the lower row has had another 2,000 ticks of Discs training.

## How to reproduce

Use a fresh local output directory. From this experiment folder run each command in order. The [Makefile](Makefile) uses the [shared targets](../dev/fixed_mask.mk) and the CPU and CUDA environments in the [topic guide](../CLAUDE.md).

```sh
export OUT=$(mktemp -d /tmp/vm199.XXXXXXXX)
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
        ./venv/bin/python -B fixed_mask_reconstruction.py --arm Routed --seed "$seed" \
        --out "$OUT") > "$OUT/reconstruction_s$seed.jsonl"
done
```

The defaults under `~/data/research/visual-motor-agent/` use `exp_00193` for the training streams and Ordinary results and `exp_00170` for recording fingerprints. Use `OTHER` to point to the archived [vm-00197](../00197-fixed-mask/README.md) mask and scores. This defaults to `exp_00197`. Set `ORDINARY` and `MIXED` for local copies and pass the corresponding `--ordinary` and `--mixed` paths to the diagnostic. CPU scoring can follow checkpoints with `make FOLLOW=1 score` once training has started. Keep four threads for exact replay.

The archive `exp_00199/` contains the mask, per-world checkpoints, final optimizer states, event and boundary logs, forecast records, `worlds.npz`, `decisions.json`, `tables.md`, `reconstruction/`, snapshots of the code, checksums, and the [comparison video](#video). The final exam on recording 2001 stayed closed.
