# F199 · How fast are repeatable hierarchical updates?

**Passed timing test** · [Plan](../tasks/00187-branch-replay.md)
· [Runner](../dev/branch_replay.py) · Code `6b9e25fb`
· `exp/00199` · [Measurements](/home/user/data/research/llm-fundamentals/exp_00199/001_replay/verified.json)

## Reproduce the reference first

[F196](../00196-branch-cost/README.md) stopped at a 3.81% relative
difference between eager and captured updates. Two ordinary eager
runs gave up to 3.798% disagreement on the same first update.
Set deterministic PyTorch execution and the cuBLAS workspace
configuration for both. Across five readers and three lengths
all repeated eager comparisons then gave zero difference. Eager
versus captured first and eighth updates agreed exactly as well.
This keeps the original 2% gate. The operation that caused the
variation remains unidentified.

## Throughput

Full four-layer forward pass, backward pass, clipping and AdamW on
a single 4090, BF16 with FP32 master parameters and deterministic
kernels. Matched synthetic byte streams and weights at each start.
After eight warmups take the median of five synchronized windows of
16 updates. Exclude graph startup. Reverse order on the second start.
Each cell is milliseconds per update for starts 1461 and 1462.

| Reader | 8 × 2,048 | 2 × 8,192 | 1 × 32,768 |
|---|---:|---:|---:|
| Dense | 12.47 / 12.49 | 21.43 / 21.48 | 97.27 / 97.40 |
| Tree | 11.98 / 11.94 | 12.21 / 12.21 | 30.65 / 30.63 |
| Tree2 | 11.95 / 11.91 | 12.41 / 12.39 | 31.23 / 31.23 |
| TreeRandom | 12.26 / 12.22 | 12.69 / 12.67 | 31.34 / 31.34 |
| Key | 12.28 / 12.29 | 12.77 / 12.72 | 31.51 / 31.52 |

Key was 1.68× and 1.69× as fast as Dense at 8K, clearing 1.25×
on both starts. At 2K the gain was just 2%. At 32K it reached
3.09×. Tree was slightly faster than Key. The 32K batches also
have twice as many tokens as the 8K batches. Compare readers
within columns. The archive records startup and process peaks.
At 8K that peak ranged from 1,086 to 2,942 MiB, increasing with
run order. Avoid comparing these peaks as isolated model costs.

Fixed 128-byte blocks, fixed width and logarithmically many
summaries per block give O(n log n) attention and selection work.
Only the offline reference searches every item in each range.
This measures deterministic training on the stated shapes.
[F201](../00201-branch-pilot/README.md) checks learning on stories.

## Verification

CPU and GPU operator tests, optimizer counts, zero rate, future
edits and the shared suite passed. Recalculation from the saved
windows reproduced the speed decision. Use the F157 archive and
its validation stream. Proceed to timing after the controls pass.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test operator preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
```
