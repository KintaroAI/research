# F176 · Restoring layer two recovers half the loss gap

**Negative on the first-layer repair · 29 December 2026** · Source `exp/00176` · Code `8d78dfe4` · [Plan](../tasks/00164-search-layers.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00176/001_layers/verified.json)

Restoring full attention in **layer two** helped most on both starts.
It recovered 53% and 52% of the loss gap between full attention and
[F175](../00175-search-reader/README.md)'s bounded search. Layer one
had large errors in individual heads in [F174](../00174-search-routes/README.md),
yet restoring it recovered only 8% and 13% of the gap. Averaging the
entire remote prefix by byte identity made quality substantially worse.

## Change just one layer

Mean+ searches the past for four 32-byte leaves per query and head,
with weighted summaries for skipped siblings. Each restoration retains
quadratic work in sequence length. These are diagnostics only. Slashes
separate starts 1461 and 1462. Loss and last-quarter loss are bits per
byte. Times cover 16 rows per start.

| Policy | Loss | Error % | Last quarter | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Full | 0.76166 / 0.75605 | 16.87 / 16.65 | 0.745 / 0.738 | 0.40 / 0.18 | 158 |
| Mean+ | 0.82290 / 0.81683 | 18.09 / 17.97 | 0.862 / 0.863 | 6.06 / 6.03 | 1,161 |
| Restore layer 1 | 0.81781 / 0.80899 | 17.98 / 17.81 | 0.846 / 0.838 | 4.99 / 4.68 | 2,653 |
| Restore layer 2 | **0.79032 / 0.78549** | 17.49 / 17.28 | 0.796 / 0.788 | 4.65 / 4.68 | 2,653 |
| Restore layer 3 | 0.80613 / 0.79577 | 17.77 / 17.49 | 0.827 / 0.818 | 4.77 / 4.68 | 2,653 |
| Restore layer 4 | 0.81777 / 0.81145 | 17.98 / 17.88 | 0.862 / 0.864 | 4.61 / 4.63 | 2,653 |
| Position | 1.02947 / 1.21489 | 22.29 / 25.27 | 1.225 / 1.541 | 4.57 / 4.58 | 1,160 |
| Byte | 1.01344 / 1.24495 | 21.96 / 25.70 | 1.175 / 1.459 | 4.62 / 4.58 | 1,160 |
| Byte with recency | 1.01561 / 1.24688 | 22.07 / 25.88 | 1.165 / 1.528 | 4.10 / 4.03 | 1,160 |

Layer two saved 0.03258 and 0.03134 bits/byte, winning all 16 rows
on each start. Paired 95% intervals were 0.02817–0.03770 and
0.02876–0.03431 (10,000 row resamples). Layer three saved 0.01676
and 0.02106. Effects need not add. Prefix states differ downstream
of each restoration. Timings are descriptive. The single restored
layer uses a different tensor layout from the batched Full model.

## First-layer grouping

The bounded alternatives replace only the first layer with 256
running groups over remote keys and values, preserving recent exact
blocks. Position groups by index modulo 256. Byte uses one group per
distinct byte. Both add log group size and mask empty bins. This
also removes earlier exact leaf reads and fine temporal boundaries
from layer one. It cannot isolate which lost detail matters. Position
and Byte reserve equal capacity but can fill different numbers of bins.

Byte cost 0.19054 and 0.42812 above Mean+. It beat Position by 0.01603
on one start and lost by 0.03006 on the other. Using search in layers
two through four saved only 0.00217 and 0.00193 versus recency on this
weak first layer. Both intervals crossed zero. Neither bounded repair
passed the quality and search tests. Next compare several summaries
within each skipped region in layer two while preserving exact reads.

## Verification and reproduction

Use the same frozen [F157](../00157-story-normalized-long/README.md)
Dense models and first 16 open F146 report rows, 131,072 targets per
start. Full and Mean+ reuse the checked F175 arrays. The 4090 used
FP32, TF32 off. No training or closed exam. These rows have informed
multiple designs.

Full and Mean+ matched the first saved row exactly. All 256 prefix
count checks passed. Every policy ignored future edits on both readers.
Maximum difference from separate FP64 grouping on 32 positions was
below 0.00000018. With equal keys the error was below 0.000004. Wrong
groups changed outputs by at least 0.89. All four fixtures and the
topic suite passed. The verifier regenerated first and last rows of
all 14 new cells and checked losses in FP64. A separate self-check
recomputed totals and intervals from saved arrays.

Use the [Makefile](Makefile) with the F146 cache and F157 and F175
archives. Run `make test preflight`, review the setup and then
`make run verify`. [Code](../dev/search_layers.py).
