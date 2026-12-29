# F180 · Sharing search improved throughput, search itself had a mixed effect

**Inconclusive · 29 December 2026** · Source `exp/00180` · Code `6f5778fb` · [Plan](../tasks/00168-search-tiled.md) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00180/001_tiled/verified.json)

**Splitting skipped regions into eight intervals helped all 16
passages in both starts.** Choosing which regions to open by query
beat recency on just one start. Time32 met the aggregate allowance
of 0.05 bits/byte above Full by a small margin on both. One start
passed all three requirements. Treat the advantage of search as open.

## From individual reads to a complete reader

[F179](../00179-attention-sharing/README.md) retained 32-query
sharing on saved attention rows. Here each of four frozen F157
layers creates its own keys and values. Each head keeps the previous
128-byte block and the causal part of this block. It opens up to
four remote 32-byte leaves. A tile always selects from its first
query, even for the last byte. All 32 queries still compute separate
attention weights. Rejected nodes provide one mean (Tree) or eight
consecutive means (Time) with log counts. Recent chooses by age.
The 1 variants rerun selection for every query.

Each start sees the same 131,072 open targets on F146 report rows
48–63. Slashes separate starts 1461 and 1462. Times cover all 16
sequences including index construction and scoring, one warmup,
FP32 with TF32 off on one RTX 4090.

| Policy | Bits/byte | Byte error % | Final quarter bits/byte | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Full | .77073 / .76044 | 17.03 / 16.79 | .759 / .747 | .19 / .18 | 158 |
| Recent32 | .83482 / .83688 | 18.35 / 18.39 | .868 / .883 | .36 / .38 | 436 |
| Tree32 | .83652 / .83126 | 18.35 / 18.23 | .872 / .874 | .41 / .43 | 436 |
| Tree1 | .82995 / .81828 | 18.16 / 17.95 | .870 / .858 | 6.35 / 6.61 | 1160 |
| TimeRecent32 | .81648 / .81584 | 17.95 / 17.96 | .837 / .850 | .37 / .38 | 552 |
| Time32 | .81975 / .81019 | 18.02 / 17.81 | .845 / .841 | .42 / .44 | 552 |
| Time1 | .81549 / .80087 | 17.84 / 17.63 | .843 / .828 | 7.14 / 7.11 | 1422 |

Time32 added 0.00425 and 0.00931 over Time1, within the 0.01
allowance. Versus recency its gain was −0.00326 [−0.00638, −0.00031]
and +0.00566 [+0.00367, +0.00774] over 10,000 paired row bootstrap
draws. Both starts needed at least +0.005 with a positive lower
bound. The gain over Tree32 was +0.01678 and +0.02108. Intervals
measure text variation within these checkpoints. The excess loss
over Full was +0.04901 and +0.04974 with both upper bounds above
+0.05. The threshold applies to point estimates.

Time32 was 16–17 times faster than the unshared reference. It
still took 2.17–2.40 times as long as Full and used more memory.
This comparison includes a different GPU implementation for shared
gathers. It cannot isolate route count or predict cached decoding
speed. Measure matched captured prompts next. Ordinary story loss
alone cannot establish distant recall.

## Reuse

[Tile kernel](../dev/attention_tiles.py) · [Reader](../dev/search_tiled.py) · [Tests](../dev/test_search_tiled.py).
Use the [Makefile](Makefile) with the F146 cache, F157 weights
and F179 scores. Run `make test preflight`, review the checks,
then `make run verify`. No training or closed exam.

The NumPy [replay tool](../../ATTENTION_REPLAY.md) matched 128
reads within 0.0000013. Earlier logits were invariant to future
edits. An earlier edit changed outputs by at least 4.92. Equal
keys reproduced dense output within 0.00000008 and key damage
changed it by at least 2.21. Independent loss error stayed below
0.000002. Gradient and mask tests and the topic suite passed. The
verifier repeated first and last rows exactly for each arm and
start. All array hashes, totals and paired intervals were also
recomputed separately.
