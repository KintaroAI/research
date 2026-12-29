# F144 · How much of the speed gap came from launch overhead?

**Complete · 29 December 2026** · Source `exp/00144` (`500f8b9b`) · [Plan](../tasks/00132-graph.md) · [Code](../dev/crossed_graph.py) · [Makefile](Makefile)

Replaying the full update as a CUDA graph saved 26.7% of Cross time at
8 × 2,048 bytes on the 4090. It saved 2.6% for full attention. Cross
still took **15.4% longer**. For one 8,192-byte sequence, captured
Cross ran **1.66× as fast** as captured Dense.

[All timings](/home/user/data/research/llm-fundamentals/exp_00144/001_graph/timing.json) · [Computed ratios and memory](/home/user/data/research/llm-fundamentals/exp_00144/001_graph/verified.json) · [Equivalence checks](/home/user/data/research/llm-fundamentals/exp_00144/001_graph/setup.json)

## Results

Wall milliseconds per update. Each entry is a median of 15 synchronized
measurements of 16 steps each. The last column compares the two captured
readers. Above one means Cross processed more bytes per second.

| Batch × bytes | Dense eager | Dense graph | Cross eager | Cross graph | Dense ms / Cross ms |
|---|---:|---:|---:|---:|---:|
| 8 × 2,048 | 8.00 | 7.79 | 12.27 | 8.99 | 0.87× |
| 1 × 2,048 | 7.50 | 1.93 | 12.21 | 1.87 | 1.03× |
| 1 × 8,192 | 8.30 | 8.10 | 12.23 | 4.89 | 1.66× |
| 1 × 16,384 | 19.84 | 19.65 | 12.14 | 9.56 | 2.05× |
| 1 × 32,768 | 64.11 | 63.94 | 21.89 | 21.52 | 2.97× |

At the primary shape the three round ratios of captured Cross time
to captured Dense time were 1.155, 1.153 and 1.156, all above the
0.95 win threshold. Only Cross passed the 10% capture improvement
criterion. Even the small single-sequence win at 2,048 changed sign
in one round. Graph setup including three warmups took a median 63 ms
for Dense and 85 ms for Cross at the primary shape. Peak allocated
memory rose from 1,076 to 1,104 MiB for Dense and 1,217 to 1,223 MiB
for Cross.

## What changed

Use the [F143](../00143-crossed/README.md) architecture unchanged,
including Flash attention, with PyTorch 2.10.0+cu128 on one RTX 4090.
In both modes copy inputs and scalar rate from device buffers, run the
BF16 forward pass with FP32 parameters and loss, backpropagate, clip
at norm one and apply fused capturable AdamW. The graph replaces
per-operation host dispatch. A new Step copies back initial weights
and clears optimizer state in place after capture. A replay overwrites
its previous result.

Use three paired rounds, seed 1441 plus round index for fresh weights
and random inputs. Shuffle the four timing jobs within each shape
and round. Warm up eight steps before timing. Discard all updates.
Exclude data loading, compilation, startup and evaluation. The fresh
eager baselines differ from F143 in host configuration, device rates,
timing protocol and update staging. Estimate capture effects from
these within-run controls only. No story quality was measured.

## Verification and use

All 80 preflight steps had correct input and rate buffers and optimizer
counters. A stale initial input and rate would have been detected on
all 70 subsequent steps. The eight-step schedule contained zero and
nonzero rates. All ten comparisons learned, with a maximum loss delta
of 0.0001231 nats and a maximum weight discrepancy of 1.06% of eager
displacement, inside 0.01 and 2% respectively. Suffix changes at the
tested cuts changed no preceding logits. Reduced precision runs need
not agree bit for bit. These checks do not guarantee identical long
trajectories. The self-review recomputed decisions from all 300 timed
samples and the ten recorded equivalence checks. The topic tests
passed before and after.

From this directory use a fresh folder with
`make preflight OUT=/tmp/f144-new`. Check setup against [the registered
limits](../tasks/00132-graph.json) before `make run verify OUT=/tmp/f144-new`.
Use graph replay for the longer TinyStories comparison on both arms
to keep optimizer and capture behavior matched. Continue to report
time measured during training.
