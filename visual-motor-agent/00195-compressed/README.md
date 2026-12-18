# vm-00195 · Compressed memories across the whole network

**Complete · 2026-12-18.** Source `exp/vm-00195` · [Task 00209](../tasks/00209-compressed.md) · [Makefile](Makefile) · [Model and encoding](../dev/compressed.py)

**Both eight-bit formats met the three-point accuracy bound in every tested case with 26.56% of the extra storage of a second full model.** The largest loss at +16 was 0.79 percentage points for the directly stored weights and 0.40 points for stored differences. Both formats used 4,370,496 extra bytes. Counting the current model too, the pair took 20,823,888 bytes, down from 32,906,784 for two full copies.

I would keep **Old8** as the simple storage baseline. Its bytes are independent of the current weights. Diff8 also passed but needs the exact weights used to create it. The selector still uses two predictors, and the experiment made no change to online learning.

![The two eight-bit formats pass in both orders. Four-bit differences pass with Discs first only.](images/compressed.png)

## How much of each skill survived?

Each old-task score is the accuracy 16 frames ahead averaged over four recordings and two seeds. Worst loss is the largest drop in percentage points relative to the full-precision selector in any single recording and seed on that earlier world.

| Format | Old ball | Worst loss | Old food | Worst loss | Passes both orders |
|---|---:|---:|---:|---:|---|
| Full | 84.90% | 0.00 | 34.23% | 0.00 | Reference |
| Half | 84.90% | 0.00 | 34.23% | 0.00 | Yes |
| Old4 | 80.25% | 10.67 | 29.03% | 8.01 | No |
| Diff4 | 83.31% | 3.57 | 34.03% | 0.78 | No |
| Old8 | 84.70% | 0.79 | 34.23% | 0.78 | Yes |
| Diff8 | 85.00% | 0.40 | 34.20% | 0.20 | Yes |

For each of the six formats the selector used the earlier model on all 4,096 old-world starts and the current one on all 4,096 new-world starts. The starts recur across formats. Old-task accuracy therefore equals the decoded earlier model's own score. On the new task, every format scored 7.25% on food after Breakout and 63.95% on balls after Discs. These two visually distinct worlds made selection easy. The difference between formats comes from how accurately they recover the old forecasts.

**Four bits came close when applied to changes.** Diff4 took 14.06% of an extra model. It passed 31 of the 32 paired checks, but located 215 balls versus 224 out of 252 on recording 1001 with training seed 2. That 3.57-point shortfall put it outside the planned bound. Storing the old weights directly at the same size produced larger shortfalls on both worlds.

### Other horizons and readers

All numbers below are percentages on the earlier task. The last column is the share of eligible targets with no detection at +16.

| Earlier task | Format | +8 | +16 | +32 | +64 | +100 | Missing |
|---|---|---:|---:|---:|---:|---:|---:|
| Ball | Full | 93.13 | 84.90 | 54.34 | 19.51 | 7.66 | 6.44 |
| Ball | Old8 | 93.08 | 84.70 | 54.24 | 19.26 | 7.66 | 6.59 |
| Ball | Diff8 | 93.08 | 85.00 | 54.49 | 19.46 | 7.46 | 6.54 |
| Food | Full | 75.98 | 34.23 | 5.62 | 0.66 | 0.66 | 3.27 |
| Food | Old8 | 75.81 | 34.23 | 5.74 | 0.54 | 0.51 | 3.27 |
| Food | Diff8 | 75.98 | 34.20 | 5.66 | 0.63 | 0.59 | 3.27 |

At +16 the alternate food centre reader gave 34.72% for Full, 34.74% for Old8 and 34.69% for Diff8. The ball scores for training seeds 1 and 2 were 81.68% and 88.11% for Full, 81.29% and 88.11% for Old8, and 81.68% and 88.31% for Diff8. For food those pairs were 34.08% and 34.38%, 34.28% and 34.18%, and 34.08% and 34.33%. The small mean changes go in both directions. We have no basis for claiming that quantization improves prediction.

## Storage and prediction

In [vm-00194](../00194-parts/README.md) keeping only one or two frozen modules was insufficient after 20k ticks in the second world. Here we spend the extra bytes on all layers. This is an inference experiment on four archived pairs of checkpoints from [vm-00190](../00190-fast-consolidation/README.md). The two worlds are scripted Breakout and moving discs. Each order has two training seeds. A full-precision model watched the first world for 120k ticks and continued learning on the other for 20k ticks. We keep that current model unchanged.

The extra payload stores either the original weights directly or their signed differences from the current model. Each payload covers all 4,113,348 learned parameters, including biases, embeddings and normalization parameters. Half stores each in IEEE FP16. The integer formats store a 32-bit scale for every 64 consecutive values in parameter order. Divide the group's maximum absolute magnitude by 7 or 127, using a scale of one for an all-zero group. Round scaled values to the nearest integer, with ties to even. The codes are biased by 7 or 127. For four bits the first value goes into the low nibble. The last group includes zero padding. The score uses the decoded FP32 parameters. For the difference formats, decoding adds the recovered differences to the exact current weights.

| Extra representation | Bytes stored | Fraction of an extra FP32 model |
|---|---:|---:|
| Full | 16,453,392 | 100.00% |
| Half | 8,226,696 | 50.00% |
| Old8 or Diff8 | 4,370,496 | 26.56% |
| Old4 or Diff4 | 2,313,792 | 14.06% |

The comparison counts the actual packed bytes, including scales and padding. It excludes shared architecture, file metadata, training state and temporary memory. The decoder still materializes a full model. The differences belong to a specific checkpoint pair. To keep learning with this method one would need to maintain a suitable reference, or update the stored differences. The experiment does not test recurrent re-encoding.

## Reading the scores

The [selector](../dev/gate.py) is the one from [vm-00192](../00192-switch-gate/README.md). Each model predicts the most recent eight **already observed** frames using the preceding 24. The one with lower summed squared pixel error gets the entire following 100-frame forecast, with ties going to the current model. It sees no world label. We reuse the archived Ordinary errors and forecasts for each identical start. We saved the decisions before forecasting with each decoded model. We also read each stored model on its own.

The four open recordings are 1001 and 3001–3003 with 256 starts each per world. Recording 2001 stays closed. A hit places a fully visible active ball or food centre within two pixels of its true position. A miss includes a failed detection. Means give equal weight to each recording and seed. At +16, for each format and training order the selected prediction must be no more than three percentage points below the full selector **in every recording, training seed and world**. The size comparison requires passing in both orders. The tests include 32 paired scores per format. This rule checks these particular recordings. It cannot establish a bound for unseen worlds.

## Reproduction

From this directory in the tagged source, use the [Makefile](Makefile) with a fresh local destination. It expects the vm-00190 checkpoints and per-object scores under `PREVIOUS`, the vm-00192 choices and summary under `GATES`, and vm-00170 recording checks under `MIXED`. Defaults use `~/data/research/visual-motor-agent/`. Use an absolute path for `PYTHON` if overriding the CPU interpreter.

```sh
OUT=$(mktemp -d /tmp/vm195.XXXXXXXX)
export OUT
make test
make -j8 score
make tables check media
```

[Encoding and inference](../dev/compressed.py) use four CPU threads per worker. The [tables](../dev/compressed_tables.py) also rebuild the original 20k scores. The [independent check](../dev/compressed_check.py) compares packed bytes and decoded model parameters, verifies the reused Ordinary errors against the original records and recounts all decisions from the saved predictions. The [movie](../dev/compressed_media.py) uses training seed 1 and four fixed starts in each world on recording 1001. Watch the observed history, the choice made on the last eight real frames, then the forecast through +32.

The data archive is `~/data/research/visual-motor-agent/exp_00195/`. Packed parameters are in `packed/` and the movie is in `videos/compressed.mp4`.

## Next

Measure the cost of accessing the compressed model while the current one keeps changing. For differences, test how errors accumulate if the reference must be updated. For direct storage, test selection when the world changes inside one observation history.
