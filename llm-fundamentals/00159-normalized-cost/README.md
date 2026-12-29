# F159 · Does pooling alone save enough time?

**Complete · 29 December 2026** · [Plan](../tasks/00147-normalized-cost.md) · [Raw timing](/home/user/data/research/llm-fundamentals/exp_00159/001_cost/timing.json) · [Verification](/home/user/data/research/llm-fundamentals/exp_00159/001_cost/verified.json)

**Yes, at long context.** Compressing old blocks while retaining
all the channels gave 1.50× the full model's training throughput
at 8,192 bytes. At 2,048 it was a tie. Splitting the channels
roughly halved the number of parameters but took longer on this
GPU with both attention choices. Keep the full projections for
the [native Tree test](../00161-tree-long/README.md).

## Normalized training update on one 4090

Milliseconds per step, lower is better. Ratios are measured targets
per second divided by Dense throughput on the same shape. Each entry
uses the median over 20 timed samples. The first three rows hold the
number of targets fixed. The last row doubles it to measure a longer
sequence. These are synthetic updates. We discarded all weights.

| Batch × bytes | Dense | Tree | Exact | Cross | Tree speed | Cross speed |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 2048 | 10.916 | 10.883 | 12.105 | 12.076 | 1.003× | 0.904× |
| 2 × 8192 | 16.752 | 11.152 | 17.942 | 12.349 | 1.502× | 1.357× |
| 1 × 16384 | 22.812 | 11.454 | 24.013 | 12.635 | 1.992× | 1.805× |
| 1 × 32768 | 73.370 | 27.563 | 76.714 | 30.895 | 2.662× | 2.375× |

Holding grouped channels fixed, pooling also gave a speedup
(17.942 / 12.349 = 1.45× at 8,192). At that length,
grouping channels cost 7% with full attention and 11% with pooling.
These include the kernels, regrouping and optimizer work. We did
not time those components separately.

## Training throughput and peak allocation

Each cell gives millions of targets per second followed by maximum
allocated MiB across four rounds. The timing job excludes the real
data resident in the full training jobs.

| Batch × bytes | Dense | Tree | Exact | Cross |
|---|---:|---:|---:|---:|
| 8 × 2048 | 1.501 / 1,405 | 1.505 / 1,527 | 1.354 / 1,378 | 1.357 / 1,500 |
| 2 × 8192 | 0.978 / 1,405 | 1.469 / 1,528 | 0.913 / 1,378 | 1.327 / 1,501 |
| 1 × 16384 | 0.718 / 1,405 | 1.430 / 1,528 | 0.682 / 1,378 | 1.297 / 1,501 |
| 1 × 32768 | 0.447 / 2,202 | 1.189 / 2,451 | 0.427 / 2,174 | 1.061 / 2,424 |

## Controls and decision

We used four layers of width 256, four 64-wide heads, the normalized
F156 forward pass and the same captured backward pass, norm clipping
and fused AdamW update. Within each round all four models had the
same byte stream and rates. Dense and Tree share full projections
(3,215,872 parameters). Exact and Cross use grouped projections with
regrouping between layers (1,643,008). The projections within each
pair started identically. Tree and Cross pool earlier blocks. Dense
and Exact use full causal attention.

The primary test required Tree throughput at least 1.25× Dense on
**every** 2 × 8,192 round. The four ratios were 1.504, 1.501,
1.503 and 1.501. All passed.
The other shapes are descriptive. The 32,768-byte run does not show
that the model learned to use that much context.

We rotated the execution order across starts 1461–1464. Each timing
job ran eight warmup steps and five synchronized windows of 16 steps.
These include fetching the device input and rate, model work and
optimizer. They exclude graph construction, evaluation, data loading
and decoding. The 64 jobs used 5,632 total updates.

Preflight and measurement took 176.45 seconds. Median graph
startup across 64 jobs took 95.85 ms (range 77.9–464.2).
All 14 checks passed. Preflight found a maximum difference of
5.33 × 10⁻¹⁵ against explicit attention at 512 bytes and zero
prefix change on suffix edits at each measured shape. Graph
and eager losses differed by at most 0.000050 nats over eight
updates. Final parameter disagreement was at most 0.39% of
eager movement. We regenerated input and rate hashes and checked
all 5,632 step counters, loss and norm records and all 320 timing
windows. These are measurements on one GPU in one session.

## Reproduce

Use the open F156 setup, a free 4090 and the topic environment.
Check the [admission measurements](/home/user/data/research/llm-fundamentals/exp_00159/001_cost/setup.json)
before timing. The closed exam stayed sealed.

```sh
export OUT=/tmp/rebuild-f159/001_cost CUDA_VISIBLE_DEVICES=1
make -C ../dev test_all
make test preflight
make run verify
make -C ../dev test_all
```

[Run cost measurements](../dev/normalized_cost.py) · [Recalculate from sample times](../dev/check_normalized_cost.py) · [Actual long-row comparison](../00157-story-normalized-long/README.md) · [Tree training](../00161-tree-long/README.md)
