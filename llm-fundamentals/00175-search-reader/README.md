# F175 · Query-based search helps, but the gaps grow with distance

**Negative on the combined test · 29 December 2026** · Source `exp/00175` · Reader `e5e0cd3c` · [Plan](../tasks/00163-search-reader.md) · [Checked results](/home/user/data/research/llm-fundamentals/exp_00175/001_reader/verified.json) · [How a summary works](/home/user/data/research/llm-fundamentals/exp_00174/001_routes/comparison.html)

**Search improved on a fixed route when both retained summaries.**
It saved 267 and 536 wrong next bytes per 131,072 targets. Full
attention still made 1,598 and 1,730 fewer mistakes than search.
Dropping the summaries damaged both models much more than changing
the selection rule.

## Real predictions from the sparse histories

Use the two frozen 3.22M-parameter [F157](../00157-story-normalized-long/README.md)
Dense checkpoints. Recompute the entire history using each policy
in all four layers. Mean ranks by similarity of the current query
to average keys. Recent opens the latest available remote blocks.
Both have exact access to the current causal block and the previous
128 bytes in whole blocks. Each opens up to four extra 32-byte leaves.
A plus sign keeps one mean KV per disjoint skipped branch with
log(count) added to its score as in [F174](../00174-search-routes/README.md).
The two policies have identical numbers of exact and summary reads.

| Policy | Bits/byte 1461 | Bits/byte 1462 | Error 1461 | Error 1462 | Seconds 1461 / 1462 | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0.76166 | 0.75605 | 16.872% | 16.646% | 0.40 / 0.18 | 158 |
| Mean | 2.94260 | 2.16389 | 57.473% | 43.507% | 4.97 / 4.77 | 687 |
| Recent | 2.53795 | 2.37561 | 51.573% | 47.115% | 4.07 / 4.08 | 687 |
| Mean+ | **0.82290** | **0.81683** | 18.091% | 17.966% | 6.06 / 6.03 | 1,161 |
| Recent+ | 0.82871 | 0.83770 | 18.295% | 18.375% | 5.33 / 5.56 | 1,161 |

Each row covers the same first 16 report sequences of 8,192 TinyStories
bytes, scored against actual next bytes. The RTX 4090 timings include
index construction and scoring, one pass per row without a separate
warm-up. Full ran first. The reference implementation materializes
per-query gathers in chunks and is much slower than fused full attention
here. The four bounded paths use linear index construction and O(T log T)
selection plus attention at fixed width. This bound alone gives no speed
guarantee.

## Two decision gates

* **Benefit over Recent+ passed.** Mean+ saved 0.00581 and 0.02086
  bits/byte, with paired 95% intervals 0.00168–0.00935 and
  0.01655–0.02528. It won on 13/16 and 16/16 rows. The planned
  margin was 0.005 in the point estimate and positive lower bounds.
* **Absolute quality failed.** Mean+ cost 0.06124 and 0.06079 above
  Full, exceeding the 0.05 allowance in both cases. The corresponding
  intervals were 0.05642–0.06642 and 0.05704–0.06428. Full won all
  rows on both starts. Intervals resample whole rows 10,000 times.

The first 2,048 bytes cost just 0.0133 and 0.0131 extra bits/byte
under Mean+. The last 2,048 cost 0.1169 and 0.1253 extra.
The pattern is consistent with compounding approximation error or
a shrinking fraction of history read exactly. This comparison
cannot separate those explanations. Next restore one layer at a
time. Only the unmodified bounded paths support a complexity claim.

## Checks and limits

The [reader](../dev/search_reader.py) pins the F174 implementation,
F157 weights, normalized Q and K, report digest and target alignment.
A separate validation sequence gave Full 0.73887 and 0.72621 bits/byte.
All-open reads at 288 sampled head positions reproduced the original
within 0.00000161. Editing the suffix had zero measured effect on
earlier logits. Keeping the last 512 input bytes fixed while changing
earlier bytes moved the final prediction in all eight checks.
Independent FP64 scoring differed by at most 0.00000186 bits.
Synthetic correct and shifted labels, four fixture tests and the topic
suite passed. The verifier replayed the first and last report rows
exactly. A separate self-check recomputed error counts, contrasts
and intervals from the per-byte arrays.

This measures a forced change to a model trained with full attention.
It does not establish the quality of training with search. Report
text is open and repeatedly used. No weights changed. No closed exam.
Reproduce with `make test preflight`, review admission, then `make run verify`
in this directory. Use the [Makefile](Makefile) overrides for the F146 cache,
F157 checkpoints and F174 archive as needed.
