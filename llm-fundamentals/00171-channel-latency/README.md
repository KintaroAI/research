# F171 · Cycle decodes 2.76 times faster at the same width

**Positive at equal width · 29 December 2026** · Source `exp/00171` · Driver `def709d5` · [Plan](../tasks/00159-channel-latency.md) · [Compare timings](/home/user/data/research/llm-fundamentals/exp_00171/001_latency/comparison.html) · [Verified data](/home/user/data/research/llm-fundamentals/exp_00171/001_latency/verified.json)

**The same-width speedup held for a single cached step.**
Cycle took 0.239 milliseconds to process byte 512, compared with
0.660 for Dense 2,048. It won all seven rounds. A much smaller
Dense 512 took 0.201 milliseconds with a quarter of the KV storage.
[F167](../00167-channel-budget/README.md) found it also beat the
original Cycle on prediction quality.

## Waiting for one new byte

[F165](../00165-channel-cost/README.md) measured training. Here
the [seven frozen readers](../00170-channel-transfer/README.md)
from start 1461 each process 511 validation bytes together,
storing every key and value in all four layers. That first
forward pass is **prefill**. For **decode**, supply byte 512,
write its keys and values into the last slot of each layer,
read all 512 positions and return logits for the following byte.
Every repetition has exactly the same history length.

Batch one on the 4090. Each operation returns the 256 logits
at its last position. We kept all ordinary attention heads
and the trained query/key normalization. KV memory below counts
only the BF16 key and value buffers. It scales with residual
width even when projection matrices become much cheaper.

## Measured service time

Milliseconds are medians of 35 groups. Each group timed 32
replays. Ratios compare within round, then take the median
of seven rounds. Above one means faster than the baseline.
A time ratio between columns can differ slightly from the
median of the individual ratios.

| Reader | KV MiB | Prefill ms | Decode ms | Prefill vs Dense 2,048 | Decode vs Dense 2,048 | Decode vs Dense 512 |
|---|---:|---:|---:|---:|---:|---:|
| Dense 2,048 | 16 | 1.79363 | 0.66048 | 1.000× | 1.000× | 0.305× |
| Cycle | 16 | 0.68800 | 0.23888 | 2.607× | 2.765× | 0.844× |
| Fixed | 16 | 0.62723 | 0.20269 | 2.859× | 3.259× | 0.995× |
| Butterfly | 16 | 1.36048 | 0.51149 | 1.319× | 1.291× | 0.394× |
| Dense 512 | 4 | 0.33597 | 0.20122 | 5.338× | 3.282× | 1.000× |
| Cycle256 | 16 | 0.79389 | 0.27372 | 2.259× | 2.413× | 0.735× |
| Layer256 | 16 | 0.77193 | 0.27414 | 2.323× | 2.410× | 0.734× |

For Cycle at 2,048 width, the prefill ratio was 2.61× and the cached
ratio was 2.76×. The complete training step showed a larger 3.89×
ratio in F165. They are different workloads. Butterfly traverses
every pairing bit inside every map. It took 0.511 ms for a cached
step, still faster than same-width Dense but over twice as long as
Cycle. Fixed came close to compact Dense on time but had the worst
byte loss of these readers.

Widening the group gave Cycle256 better byte prediction than Dense
512 and cost another 0.073 ms per cached step. A closer quality
match is Dense 768. [F172](../00172-channel-neighbors/README.md)
measures that separate comparison with both starts.

## Controls and limits

Compared CPU FP64 cached outputs against full readers. On CUDA,
poisoned cache slots before filling them and checked that decoding
kept the first 511 positions unchanged. Changing inputs and separately
erasing old values changed the answers. On two real prefixes per
model, compared cached and full readers. Maximum probability
difference was 0.00058273, maximum total variation was 0.00058329
and the captured and eager cache paths differed by at most
0 probability. Checked every model again during timing.

Used flash attention, FP32 residuals, precomputed positions
and BF16 projections prepared in advance. Timed CUDA graphs
with synchronized events. Warmed both operations twelve times
per model. Rotated the seven readers through all positions,
then independently rebuilt every timing and decision from
the 490 group measurements. The primary cached step requires
1.10× median speed and six of seven faster rounds for Cycle
over Dense 2,048, with the reciprocal rule for a slowdown.
Other comparisons are descriptive. One GPU, one set of
weights, one prompt length and repeated device-side work.
These times exclude moving inputs, sampling and application
overhead. A growing sequence, different batch size or fused
kernels could change the result. Ordinary context still costs
quadratic work to prefill and linear work for the final query.

## Reproduce

Use the topic environment, F146 validation cache, F166–F170
artifacts and an otherwise idle original 4090. Use a fresh
output directory. Inspect [admission](../tasks/00159-channel-latency.json)
before timing.

```sh
make test preflight
make run verify page
```

See the [KV code](../dev/channel_kv.py), [timer](../dev/channel_latency.py),
[verification](../dev/check_channel_latency.py) and [viewer](../dev/show_channel_latency.py).
