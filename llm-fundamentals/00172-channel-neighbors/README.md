# F172 · Dense 768 is faster than Cycle256 at similar prediction quality

**Negative for Cycle256 · 29 December 2026** · Source `exp/00172` · Driver `b0f6c518` · [Plan](../tasks/00160-channel-neighbors.md) · [Interactive timings](/home/user/data/research/llm-fundamentals/exp_00172/001_neighbors/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00172/001_neighbors/verified.json) · [All eight studies](guide.md)

**Dense 768 won eight of eight cached rounds on each start.**
It took 0.236–0.237 ms against 0.273–0.274 ms for Cycle256 at width
2,048. Cycle256 took 15–16% longer. It had 9.8% fewer parameters.
The narrower Dense also needed less KV storage, trained faster
and scored slightly better on held-out bytes.

## The practical comparison

All eight models trained on the 4090 for 20,000 steps of 4 × 512
bytes. The first four numeric columns use the original records from
[F167](../00167-channel-budget/README.md) and
[F169](../00169-channel-groups/README.md), with the start number in
the first column after the model. The final three describe frozen
inference here. Every head has width 64. Every model uses four
layers and ordinary full causal attention. Cycle256 pairs groups
of 128 channels and changes partners after each projection.

| Model | Start | Parameters | Bits/byte | Train s | KV MiB | Prefill ms | Decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense 512 | 1461 | 12,723,200 | 0.85530 | 67.8 | 4 | 0.33534 | 0.20038 |
| Dense 512 | 1462 | 12,723,200 | 0.85875 | 68.1 | 4 | 0.33529 | 0.20022 |
| Dense 768 | 1461 | 28,521,984 | 0.82227 | 134.5 | 6 | 0.50926 | 0.23720 |
| Dense 768 | 1462 | 28,521,984 | 0.82486 | 135.0 | 6 | 0.51186 | 0.23627 |
| Dense 1,024 | 1461 | 50,612,224 | 0.80758 | 203.9 | 8 | 0.65020 | 0.28282 |
| Dense 1,024 | 1462 | 50,612,224 | 0.81003 | 204.1 | 8 | 0.64689 | 0.28182 |
| Cycle256 | 1461 | 25,726,976 | 0.82989 | 226.2 | 16 | 0.79102 | 0.27328 |
| Cycle256 | 1462 | 25,726,976 | 0.82967 | 226.8 | 16 | 0.78581 | 0.27357 |

The primary comparison was chosen after seeing the earlier loss
and [F171](../00171-channel-latency/README.md) timing results,
before measuring either Dense 768 or Dense 1,024 in this test.
Dense 768 led Cycle256 in prediction by 0.00762 and 0.00482
bits per byte. This is a close empirical match. The different
widths also change head count, cache size and activation traffic.
We cannot assign the result to a single kernel.

## Decision

Compute median times within round. Divide Dense 768 by Cycle256,
then take the median over the eight round ratios within each start.
Ratios below one favor Dense. A Cycle256 win requires at least 1.10×
and seven faster rounds out of eight on both starts. Apply the
reciprocal rule for a Dense win. Other contrasts are descriptive.

| Start | First 511 bytes | One cached byte | Rounds faster for Cycle256 |
|---:|---:|---:|---:|
| 1461 | 0.64367× | 0.86792× | 0/8 |
| 1462 | 0.65135× | 0.86347× | 0/8 |

At the same width in F171, Cycle256 decoded 2.41× faster than
Dense 2,048. With width open, Dense 768 was a stronger baseline.
Even Dense 1,024 came within 4% of the Cycle256 cached time and
had better quality. If speed is paramount, Dense 512 was the
fastest of these four at a cost in ordinary next-byte loss.

## Checks and limits

Use exactly the [F171 cache](../dev/channel_kv.py) and
[timer](../dev/channel_latency.py) with the original checkpoint
hashes. Batch one, real device-resident validation bytes, stored
BF16 keys and values, BF16 projection weights prepared once, FP32
residuals. Prefill stores the first 511 positions. Decode overwrites
the final position and uses all 512 keys to produce logits for
the next byte. Both operations include the last-position readout.
Only the cache itself counts toward KV memory.

Short CPU double-precision tests matched ordinary forwards for all
four shapes. On the GPU each operation agreed with the ordinary
model on both prefixes within 0.000182 maximum absolute probability
and 0.000197 total variation. Graph replay matched eager cache outputs.
Poisoned slots were filled, the old prefix stayed intact and
erasing stored values changed predictions. Twelve warmups,
eight rotating rounds, five groups of 32 replays per operation
and model. Rebuilt the results from all 640 event groups.
Table times are the median of 40 group means per start and operation.

Fixed lengths, one GPU and repeated device-side work limit the result.
This omits host sampling, scheduling and transfers. It cannot
estimate growing-cache serving speed, tell us how the ranking
changes with batch size or establish general language quality.

## Reproduce

Use the original 4090, F146 validation cache and F166 through
F171 archives. Use a fresh output directory. Inspect the
[admission evidence requirements](../tasks/00160-channel-neighbors.json)
before timing.

```sh
make test preflight
make run verify page
```

[Driver](../dev/channel_neighbors.py) · [Independent verification](../dev/check_channel_neighbors.py) · [Viewer](../dev/show_channel_neighbors.py)
