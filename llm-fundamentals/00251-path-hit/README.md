# F251 · Which selected paths recover the distant name?

**Passed on both starts** · [Plan](../tasks/00239-path-hit.md)
· [Implementation](../dev/path_hit.py) · [Tests](../dev/test_path_hit.py)
· [Independent audit](../dev/audit251.py) · Source `d063f9ce` · `exp/00251`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00251/001_hit/verified.json)
· [Example paths](/home/user/data/research/llm-fundamentals/exp_00251/001_hit/traces.json)

**The paths whose starting intervals touched the earlier
name accounted for almost every rescued choice.** Keeping
only those paths retained 123 of 124 rescues on one start and
119 of 121 on the other. Removing them lost 117 rescues on
each. About 19% of the selected paths touched the name.

This localizes the useful computation to opening those intervals.
A path may expose a neighboring byte, part of the spelling,
or a hidden state that already encodes context. The intervention
does not establish literal copying of the whole name.

## Hold the original choices fixed

Use the two frozen [F157](../00157-story-normalized-long/README.md)
starts and every [F242](../00242-path-transfer/README.md) report
story. The 256 prompts have 800–1,279 intervening bytes, with
the earlier spelling initially pooled at every answer query in
the final layer. Use FP32 at 8,192 bytes on one RTX 3090.

Run [Recent](../00230-forest-frontier/README.md) through the
first three layers. At each answer byte, each fourth-layer head
selects the usual [four paths](../00236-forest-paths/README.md).
Rank by query dot mean key before adding the group-size bias.
Split each selected interval to an individual key by following
the better-scoring child at each fork and preserving the sibling.

Only after those decisions, mark any selected parent containing
at least one byte of the earlier name. This is a **hit** even
if its terminal key is outside the name. Mark overlaps with
the preceding equal-length span separately. Each intervention
keeps some paths and restores the original parent means on
the rest. Keep all remaining votes and normalize the resulting
disjoint cover once. There is no reranking or replacement.

* **Base** leaves the entire cover unchanged.
* **Key4** opens all four selected paths.
* **Hit** opens only selected parents touching the name.
* **Miss** opens all selected parents that miss it.
* **Before** opens selected parents touching the preceding span.
* **BeforeOnly** keeps just the preceding-span parents that
  miss the name. This removes parents shared by the two spans.

Only Base and Key4 are usable readers. The other settings
require the earlier address for the intervention.

## Which rescues survive?

Each story has two versions of the first name and two complete
answer candidates. Sum the causal log probabilities of each
candidate. A pair wins only when both first-name versions
strictly prefer their matching answers. The fixed rescued set
contains Key4 wins that Base lost.

Sufficiency asks whether Hit still wins that same rescued
story. Necessity asks whether Miss loses it. Both rates had
to reach 80% separately on each start.

| Start | Rescued | Sufficient | Rate [95%] | Necessary | Rate [95%] |
|---|---:|---:|---|---:|---|
| 1461 | 124 | 123 | 99.2% [97.6, 100] | 117 | 94.4% [90.3, 97.6] |
| 1462 | 121 | 119 | 98.3% [95.9, 100] | 117 | 96.7% [93.4, 99.2] |

On 116 and 115 rescues, respectively, the two conditions held
for the same story. Either subset alone sufficed on 7 and 4.
Only their combination won on 1 and 2. No rescue was unique
to Miss. These conclusions concern this particular final-layer
intervention with the original selected paths held fixed.

## All 256 stories

Gained / lost counts how many stories each row wins exclusively
against the column's reader and vice versa. The influence is
the median half-change in spelling log odds in bits. Match / swap
gives mean cost per complete name in bits.

| Start | Reader | Wins | 800–1,023 /189 | 1,024–1,279 /67 | vs Base | vs Key4 | Influence | Match / swap | Reversed |
|---|---|---:|---:|---:|---|---|---:|---|---:|
| 1461 | Base | 79 | 66 | 13 | 0 / 0 | 0 / 124 | 2.55 | 9.07 / 12.30 | 0 |
| 1461 | Key4 | 203 | 160 | 43 | 124 / 0 | 0 / 0 | 7.60 | 5.64 / 13.33 | 0 |
| 1461 | Hit | 205 | 159 | 46 | 126 / 0 | 3 / 1 | 7.60 | 5.51 / 13.23 | 0 |
| 1461 | Miss | 78 | 66 | 12 | 7 / 8 | 0 / 125 | 2.59 | 9.20 / 12.42 | 0 |
| 1461 | Before | 106 | 86 | 20 | 27 / 0 | 0 / 97 | 3.78 | 7.98 / 12.51 | 0 |
| 1461 | BeforeOnly | 80 | 67 | 13 | 1 / 0 | 0 / 123 | 2.55 | 9.06 / 12.29 | 0 |
| 1462 | Base | 79 | 68 | 11 | 0 / 0 | 1 / 121 | 2.72 | 8.85 / 11.93 | 0 |
| 1462 | Key4 | 199 | 157 | 42 | 121 / 1 | 0 / 0 | 7.77 | 5.40 / 13.40 | 0 |
| 1462 | Hit | 202 | 158 | 44 | 123 / 0 | 5 / 2 | 7.72 | 5.28 / 13.30 | 0 |
| 1462 | Miss | 75 | 67 | 8 | 4 / 8 | 0 / 124 | 2.71 | 9.01 / 12.08 | 0 |
| 1462 | Before | 121 | 97 | 24 | 42 / 0 | 2 / 80 | 3.76 | 7.70 / 12.24 | 0 |
| 1462 | BeforeOnly | 80 | 69 | 11 | 1 / 0 | 1 / 120 | 2.72 | 8.85 / 11.93 | 0 |

Compare Hit against each control. Positive differences favor Hit.
Brackets give 95% percentile intervals over 5,000 paired whole-story
draws using NumPy seed 251. Draw the fixed rescued sets separately
for the conditional estimates above.

| Start | Control | Gained / lost | Change in points |
|---|---|---|---|
| 1461 | Base | 126 / 0 | +49.2 [+43.0, +55.1] |
| 1461 | Key4 | 3 / 1 | +0.8 [-0.8, +2.3] |
| 1461 | Miss | 127 / 0 | +49.6 [+43.7, +55.5] |
| 1461 | BeforeOnly | 125 / 0 | +48.8 [+42.6, +54.7] |
| 1462 | Base | 123 / 0 | +48.0 [+41.8, +53.9] |
| 1462 | Key4 | 5 / 2 | +1.2 [-0.8, +3.1] |
| 1462 | Miss | 127 / 0 | +49.6 [+43.8, +55.9] |
| 1462 | BeforeOnly | 122 / 0 | +47.7 [+41.8, +53.9] |

Hit beat both Miss and BeforeOnly by far more than the
required five points, with positive lower bounds. It ended two
and three wins ahead of Key4. Both intervals for that smaller
difference include zero. Miss alone stayed near Base even
though it retained more than four times as many paths as Hit.

The location control illustrates the importance of checking
overlap. Before won 106 and 121 pairs. After excluding its
parents that also touched the name, BeforeOnly won 80 on each
start. BeforeOnly keeps fewer paths, so this is a location
diagnostic with different amounts of refinement.

## What the paths actually expose

There are 3,468 answer-byte queries per start over the four
presentations per story, each with four heads. Kept counts
retained paths out of 55,488. Shared counts those intersecting
both the spelling and the adjacent span. Touched counts stories
with at least one retained path at the first or any answer byte.
Whole uses the stricter criterion that one head exposed the
entire earlier name as individual entries in at least one
presentation. Individual counts single-byte entries among all
earlier spelling bytes across query-head combinations. Splits
and final live entries are means per query and head.

| Start | Reader | Kept | Shared | Touched first / any | Splits | Live | Individual | Whole first / any |
|---|---|---:|---:|---|---:|---:|---|---|
| 1461 | Base | 0 | 0 | 0 / 0 | 0.000 | 1297.60 | 0 / 47952 | 0 / 0 |
| 1461 | Key4 | 55488 | 2586 | 256 / 256 | 5.766 | 1303.37 | 16716 / 47952 | 90 / 173 |
| 1461 | Hit | 10348 | 2586 | 233 / 256 | 0.920 | 1298.52 | 16716 / 47952 | 90 / 173 |
| 1461 | Miss | 45140 | 0 | 256 / 256 | 4.846 | 1302.45 | 0 / 47952 | 0 / 0 |
| 1461 | Before | 3735 | 2586 | 170 / 194 | 0.349 | 1297.95 | 3047 / 47952 | 0 / 0 |
| 1461 | BeforeOnly | 1149 | 0 | 72 / 101 | 0.097 | 1297.70 | 0 / 47952 | 0 / 0 |
| 1462 | Base | 0 | 0 | 0 / 0 | 0.000 | 1297.60 | 0 / 47952 | 0 / 0 |
| 1462 | Key4 | 55488 | 2545 | 256 / 256 | 5.952 | 1303.56 | 17030 / 47952 | 93 / 174 |
| 1462 | Hit | 10317 | 2545 | 235 / 256 | 0.938 | 1298.54 | 17030 / 47952 | 93 / 174 |
| 1462 | Miss | 45171 | 0 | 256 / 256 | 5.014 | 1302.62 | 0 / 47952 | 0 / 0 |
| 1462 | Before | 3722 | 2545 | 183 / 203 | 0.362 | 1297.97 | 3102 / 47952 | 0 / 0 |
| 1462 | BeforeOnly | 1177 | 0 | 84 / 113 | 0.098 | 1297.70 | 0 / 47952 | 0 / 0 |

Of the 55,488 paths, 18.65% and 18.59% touched the spelling.
The name was touched at some point on every story. One head
exposed all of it at once on only 173 and 174 stories.

A descriptive cross-check shows why this distinction matters.
Among the rescued pairs, 43 and 47 never had the entire name
visible at once to a single head in any presentation. Hit alone
still won 42 and 45 of those. On eight rescues per start,
no initial answer query even had a hit. All eight survived
Hit because later queries can open different paths. In trace
example 20 (Tom / Sam, 1,215 intervening bytes), neither start
hit the source on the first query and both recovered the pair.
A first-query visualization shows only that instant.

All selective interventions pay for the original Key4 discovery.
With parents that were later dropped, this comes to 1,309.14
and 1,309.51 scored keys per head per answer query, or 1,384.31
including padding. Native Base needed 1,297.60, or 1,336.31
padded. The smaller numbers of retained splits are explanatory.
They confer no measured speedup. A useful follow-up is to keep
the same selected intervals and selectively obscure the name
or its neighbors inside each one before recomputing the read.

## Checks and scope

[Admission](../tasks/00239-path-hit.json) verified all 1,056
variants including eight pilots. F242's Dense controls solved
178 and 206 pairs. Both endpoint readers exactly reproduced
the original paired decisions and coverage, with maximum
complete spelling drift of 0.000014 bits across 4,096 scores.
All 3,712 pilot interval classifications and 96 direct FP64
attention checks passed. The largest attention error was
below 3.33e−7. Restoring all or no parents matched the native
readers exactly. Suffix edits left earlier logits unchanged,
visible edits changed all policies and removing the openings
changed attention on both starts.

A fresh process reproduced all scores with alternate FP64
reductions within 1e−6 bits. The independent CPU audit checked
decisions, interval statistics, path counts and traces. The
trace file records the first eight report examples per gap
band, both earlier spellings, the first answer query, every
head's four original parents, depths, leaves, disjoint pieces
and all score matrices. Offsets are zero-based, intervals
exclude the right endpoint and matrix entries are log2
probabilities. The four CPU tests and both shared suites passed.

This is a diagnostic on open development prompts, at the
positions needed to score the answers. There was no training,
timing comparison or closed exam. It cannot establish how
often a reader retrieves other types of information.

Use the [Makefile](Makefile), F157 and F242 archives including
the packed streams, and F146 cache. With `CACHE` set to the
absolute cache path, run from this directory on the RTX 3090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

After checking admission run in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
