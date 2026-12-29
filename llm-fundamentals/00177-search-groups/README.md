# F177 · Keeping several summaries helps, learned grouping has no clear lead

**Negative on the combined test · 29 December 2026** · Source `exp/00177` · Code `cbeda5ee` · [Plan](../tasks/00165-search-groups.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00177/001_groups/verified.json)

**Eight summaries per skipped region in layer two improved prediction
on every row for both starts** when grouped by time or key similarity.
The best policy changed between starts. Both still exceeded the
0.05 bits/byte allowance against Full. Keep time subdivisions for a
simple control. The learned grouping did not earn its extra complexity.

## Controlled change

[F176](../00176-search-layers/README.md) identified layer two by
restoring full attention. Keep [F175](../00175-search-reader/README.md)
Mean+ everywhere. Within each rejected node in layer two only, replace
its single mean with eight equal consecutive intervals (Time), groups
by position modulo eight (Interleaved) or groups by nearest key center
(Similar). Every group retains a mean key and mean value, weighted by
its count. Empty groups have zero weight. The exact search stays the
same in layer two. Later states can change. Recent variants choose
by recency in all layers with the same summary rule and allocated slots.

Each of the two frozen F157 starts uses 16 open report rows 16–31
outside F175's sample, 131,072 targets. Times are descriptive seconds
for all 16 rows including building the tree. The RTX 4090 used FP32,
TF32 off. Slashes separate starts 1461 and 1462.

| Policy | Bits/byte | Byte error % | Last quarter bits/byte | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Full | 0.74135 / 0.73425 | 16.50 / 16.34 | 0.760 / 0.752 | 0.40 / 0.18 | 158 |
| Mean+ | 0.80211 / 0.79184 | 17.55 / 17.59 | 0.874 / 0.869 | 6.27 / 6.32 | 1,161 |
| Time | 0.79659 / 0.78513 | 17.48 / 17.41 | 0.864 / 0.856 | 6.36 / 6.46 | 1,422 |
| Interleaved | 0.80076 / 0.79007 | 17.54 / 17.56 | 0.872 / 0.865 | 6.41 / 6.39 | 1,422 |
| Similar | 0.79489 / 0.78570 | 17.43 / 17.44 | 0.861 / 0.853 | 6.38 / 6.42 | 1,422 |
| Time with recency | 0.80321 / 0.80443 | 17.67 / 17.79 | 0.869 / 0.878 | 5.64 / 5.64 | 1,422 |
| Similar with recency | 0.80216 / 0.80475 | 17.65 / 17.82 | 0.866 / 0.876 | 5.63 / 5.62 | 1,422 |

Time saved 0.00552 and 0.00671 bits/byte against Mean+ and 0.00662
and 0.01930 against matching recency. Similar saved 0.00722 and
0.00614 against Mean+ and 0.00727 and 0.01905 against recency.
All eight lower paired 95% bounds were positive (10,000 row resamples).
Time remained 0.05524 and 0.05088 above Full. Similar remained
0.05353 and 0.05145 above Full.

Similar's gain over Time was 0.00170 [0.00058, 0.00293] and
−0.00057 [−0.00161, 0.00057]. Neither clears 0.005. The codebooks
used 20 Lloyd iterations on each head's keys at 32,768 training
positions after the original first-layer search (0.410 and 0.406
seconds including extraction). No Transformer weights changed.
All sparse paths still take O(T log T) at fixed width and budget.
The implementation remains much slower than Full at this length.
No closed exam. These are open, previously studied TinyStories texts.

## Checks and reuse

Both original row-zero losses matched exactly. Group counts and
winner identities passed. All ten suffix checks were invariant. The
[independent FP64 reader](../dev/search_groups_reference.py) agreed
within 0.00000013 on 40 real queries. On identical-key groups the
maximum error was below 0.00000030. Damaged assignments changed
outputs by at least 0.046. Four fixture tests and the topic suite
passed. The verifier replayed the first and last rows exactly for
every policy and start. A separate self-check recomputed totals
and bootstrap intervals from the arrays.

Use the [Makefile](Makefile) with the F146 cache, F157 models and
F175 scores. Run `make test preflight`, review admission, then
`make run verify`. [Code](../dev/search_groups.py). Next isolate
attention approximations on recorded queries so a new technique
can be tested before running the model again.
