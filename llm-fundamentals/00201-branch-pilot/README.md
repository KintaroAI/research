# F201 · Exceptional keys on real stories

**Pilot passed** · [Design](../tasks/00189-branch-pilot.md)
· [Runner](../dev/branch_pilot.py) · Code `f20a1ccc` · `exp/00201`
· [Recomputed validation](/home/user/data/research/llm-fundamentals/exp_00201/001_pilot/verified.json)

## Question and setup

Do the five [timed readers](../00199-branch-replay/README.md)
learn on real data? Start from identical seed 1461 weights. Train
with 2 × 8,192 TinyStories bytes per update for 6,000 updates,
98,304,000 targets per model. Keep the F157 schedule and draws
for later continuation. Identical four layers, width 256, 3,215,872
parameters. BF16 deterministic training on one 4090. Count only
synchronized update time including the input gather, clipping and
optimizer. Run order follows the table. Key preserves a tournament
winner and a mean per older interval. TreeRandom keeps a random
entry and the remaining mean. Tree2 uses two chronological means.

## Results

All validation bytes in 64 rows. Edge measures the first 16 positions
of each 128-byte block. Lower loss is better.

| Reader | Bits per byte | Edge | Accuracy | Seconds | Dense speed ratio |
|---|---:|---:|---:|---:|---:|
| Dense | 1.82117 | 1.83178 | 61.62% | 128.80 | 1.00× |
| Key | 1.24855 | 1.39051 | 73.02% | 76.75 | 1.68× |
| Tree | 1.32397 | 1.45047 | 71.39% | 73.92 | 1.74× |
| TreeRandom | 1.31300 | 1.47156 | 71.64% | 76.35 | 1.69× |
| Tree2 | 1.32930 | 1.45809 | 71.30% | 74.76 | 1.72× |

All models beat the 3.29849 training bigram and qualified to continue.
Key beat TreeRandom by 0.06445 bits and Tree by 0.07542 bits.
Most of the early lead over Dense was common to the hierarchy.
Key also had a 0.142-bit edge penalty relative to its own average.
One initialization and the first 6% of a schedule cannot establish
the final ranking or the use of remote information. Carry every
reader to [F202](../00202-branch-long/README.md).

## Checks and reproduction

F157 input and schedule hashes matched. Future edits had zero
prefix effect. The first step after restoring an independent
100-update run matched all weights and optimizer buffers exactly
for every arm. All counters finished at 6,000. Independent FP64
normalization from the five reloaded checkpoints agreed within
0.000000008 bits. Three tests and the shared suite passed.
No report rows or name probes were scored. Use the F157 cache
and F199 timing evidence. Check the setup before fitting.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
```
