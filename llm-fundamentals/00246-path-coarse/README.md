# F246 · How much coarser can the initial four-path read be?

**Negative** · [Plan](../tasks/00234-path-coarse.md)
· [Study](../dev/path_coarse.py) · [Tests](../dev/test_path_coarse.py)
· [Recount](../dev/audit246.py) · Source `bcc7bef2` · `exp/00246`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00246/001_coarse/verified.json)

**Four paths tolerated one extra averaging level. They missed
the target with two.** With twice the original group width, Key4
won 171 and 173 of 256 paired names. At four times the width
it won 151 and 148, below the required 163 and 165. A wider
32-path search met the separate recovery test at both 4× and
8×. Neither width of search met the count targets at 16×.

## Same stories, wider averages

Keep [F242](../00242-path-transfer/README.md) inputs, initial
weights, layers one to three and the exact fourth-layer window
unchanged. Test both frozen F157 readers in FP32 on one RTX 4090.
All 256 paired stories retain their original name positions and
800–1,279 intervening bytes. At 1×, first letters sit in groups
of two original keys in 171 stories, four in 84 and eight in one.

In layer four keep the current causal block and four preceding
128-byte blocks exact. Start with [Recent](../00230-forest-frontier/README.md)
in the older region. Within every older node average neighboring
entries, including entries previously representing individual
keys. At 4× the 128 entries become 32 groups. The first letters
now sit in groups of eight, 16 or 32 original keys. All children
and the original keys remain in the archive.

Base reads only the initial partition. Key4 and Key32 rank pooled
entries per head by query dot mean key, follow the stronger child
at each split down to an exact entry and retain the sibling.
Shift4 and Shift32 move each start by half its parent node
before the same descent. Each original byte contributes once
through a softmax with log group size bias. The known locations
are used for coverage measurements only.

## Paired spelling results

Count a win when both complete name preferences follow the first
mention. Compare the two candidate log probabilities byte by
byte, always using preceding logits. Key4 bits measure mean cost
of the correct name. Influence is the median half change in log
odds in bits. Dense achieved 178 / 206 in F242, compared to
203 / 199 for the original Key4.

| Seed | Factor | Base | Key4 | Shift4 | Key32 | Shift32 | Key4 bits | Influence | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1461 | 1× | 79 | 203 | 79 | 197 | 92 | 5.64 | 7.60 | pass |
| 1461 | 2× | 29 | 171 | 29 | 192 | 39 | 6.53 | 6.67 | pass |
| 1461 | 4× | 8 | 151 | 9 | 178 | 34 | 7.19 | 5.86 | miss |
| 1461 | 8× | 2 | 130 | 5 | 164 | 75 | 7.88 | 4.14 | miss |
| 1461 | 16× | 2 | 112 | 9 | 145 | 133 | 8.59 | 3.18 | miss |
| 1462 | 1× | 79 | 199 | 80 | 201 | 89 | 5.40 | 7.77 | pass |
| 1462 | 2× | 34 | 173 | 36 | 199 | 48 | 6.31 | 7.12 | pass |
| 1462 | 4× | 13 | 148 | 15 | 185 | 46 | 6.88 | 6.17 | miss |
| 1462 | 8× | 8 | 140 | 10 | 175 | 77 | 7.56 | 4.81 | miss |
| 1462 | 16× | 4 | 112 | 9 | 151 | 134 | 8.21 | 3.33 | miss |

The registered primary test requires **both 2× and 4×** to
pass on both starts. Require positive influence and at least
80% of both reference counts, hence at least 163 / 165 wins.
Also require gains of at least five percentage points over
both Base and Shift4, each with positive lower 95% bounds.
Larger factors are diagnostics.

The primary result is negative. The deciding failure was the
absolute count. At 4×, Key4 still gained over 51 percentage
points against both controls on each start. The initial Base
read had deteriorated to just eight and 13 wins. At 16×,
correct names cost almost three extra bits on average compared
with the original Key4 and median influence more than halved.

## Which stories changed?

Each contrast shows stories gained / lost by Key4 against the
named reference. Changes are differences in percentage points.
Resample whole stories 5,000 times with NumPy seed 246, sharing
draws across readers, resolutions and starts. These descriptive
intervals hold model weights fixed.

| Seed | Factor | vs Base | Change [95%] | vs Shift4 | Change [95%] | vs 1× Key4 |
|---|---|---|---|---|---|---|
| 1461 | 1× | 124 / 0 | +48.44 [+42.19, +54.69] | 124 / 0 | +48.44 [+42.19, +54.69] | 0 / 0 |
| 1461 | 2× | 142 / 0 | +55.47 [+49.22, +61.33] | 142 / 0 | +55.47 [+49.22, +61.33] | 3 / 35 |
| 1461 | 4× | 143 / 0 | +55.86 [+49.61, +61.72] | 143 / 1 | +55.47 [+49.22, +61.72] | 4 / 56 |
| 1461 | 8× | 129 / 1 | +50.00 [+43.75, +56.25] | 128 / 3 | +48.83 [+42.19, +55.47] | 5 / 78 |
| 1461 | 16× | 112 / 2 | +42.97 [+36.72, +49.22] | 106 / 3 | +40.23 [+33.98, +46.48] | 4 / 95 |
| 1462 | 1× | 121 / 1 | +46.88 [+40.62, +53.12] | 120 / 1 | +46.48 [+40.23, +52.73] | 0 / 0 |
| 1462 | 2× | 139 / 0 | +54.30 [+48.05, +60.16] | 137 / 0 | +53.52 [+47.27, +59.38] | 4 / 30 |
| 1462 | 4× | 136 / 1 | +52.73 [+46.87, +58.98] | 135 / 2 | +51.95 [+45.70, +58.20] | 2 / 53 |
| 1462 | 8× | 132 / 0 | +51.56 [+45.70, +57.81] | 132 / 2 | +50.78 [+44.53, +57.03] | 1 / 60 |
| 1462 | 16× | 108 / 0 | +42.19 [+36.33, +48.44] | 104 / 1 | +40.23 [+34.38, +46.48] | 1 / 88 |

## Do more paths help?

For each failed factor, require Key32 to meet the same count
and influence floors and gain five percentage points or more
over both Key4 and Shift32 with positive paired lower bounds
on both starts. The last column applies the criteria on one
start. The comparisons below use Key32 as the first reader.

| Seed | Factor | vs Key4 | Change [95%] | vs Shift32 | Change [95%] | Key32 bits | Clears |
|---|---|---|---|---|---|---|---|
| 1461 | 1× | 1 / 7 | -2.34 [-4.69, -0.39] | 106 / 1 | +41.02 [+34.77, +47.27] | 5.50 | no |
| 1461 | 2× | 27 / 6 | +8.20 [+3.91, +12.50] | 153 / 0 | +59.77 [+53.52, +65.62] | 5.79 | yes |
| 1461 | 4× | 32 / 5 | +10.55 [+6.25, +14.84] | 146 / 2 | +56.25 [+50.00, +62.50] | 6.22 | yes |
| 1461 | 8× | 38 / 4 | +13.28 [+8.59, +17.97] | 90 / 1 | +34.77 [+28.91, +40.62] | 6.72 | yes |
| 1461 | 16× | 40 / 7 | +12.89 [+8.20, +17.97] | 17 / 5 | +4.69 [+1.17, +8.20] | 7.22 | no |
| 1462 | 1× | 6 / 4 | +0.78 [-1.56, +3.52] | 112 / 0 | +43.75 [+37.89, +49.61] | 5.38 | no |
| 1462 | 2× | 28 / 2 | +10.16 [+6.25, +14.06] | 151 / 0 | +58.98 [+53.12, +64.84] | 5.60 | yes |
| 1462 | 4× | 38 / 1 | +14.45 [+10.16, +19.14] | 139 / 0 | +54.30 [+48.44, +60.16] | 5.90 | yes |
| 1462 | 8× | 40 / 5 | +13.67 [+8.59, +18.37] | 98 / 0 | +38.28 [+32.42, +44.14] | 6.39 | yes |
| 1462 | 16× | 45 / 6 | +15.23 [+10.16, +20.31] | 21 / 4 | +6.64 [+3.12, +10.55] | 6.94 | no |

At 4×, Key32 gained 27 and 37 pairs over Key4, reaching 178
and 185 wins. At 8×, its 164 and 175 wins included a narrow pass
on the first start, just one pair over the required minimum.
At 16× it opened 32 of only 40 or 48 pooled entries. The
displaced search then shared about three quarters of those
choices. Both searches had to work from coarse groups.

## What the searches touched

Contact is the fraction of heads at the first answer query where
at least one chosen starting interval touched the earlier spelling,
for Key4 / Shift4. Outside is the fraction of individual Key4
starts that missed it. Neither measure establishes whether a group
contains useful evidence. A large interval can touch a name by
chance. Overlap is the fraction of original choices also picked
by the displaced control for four / 32 starts.

Whole counts stories where one head exposed every byte of the
earlier name as individual keys in any presentation. The two
numbers cover the first query / any query in the answer.
Exposure can become easier when earlier entries split into
individual keys and harder when a path retains a pooled sibling.

| Seed | Factor | Contact K4 / S4 | Outside K4 | Whole K4 | Overlap K4 / K32 | Whole K32 |
|---|---|---|---|---|---|---|
| 1461 | 1× | 38.3% / 1.9% | 88.0% | 90 / 173 | 1.0% / 10.8% | 177 / 203 |
| 1461 | 2× | 32.3% / 2.3% | 90.1% | 32 / 64 | 1.3% / 12.8% | 55 / 92 |
| 1461 | 4× | 39.8% / 4.0% | 88.9% | 14 / 29 | 2.1% / 26.7% | 30 / 52 |
| 1461 | 8× | 48.0% / 7.0% | 87.5% | 3 / 11 | 5.1% / 50.7% | 11 / 27 |
| 1461 | 16× | 50.4% / 12.2% | 87.1% | 1 / 2 | 12.5% / 77.0% | 5 / 9 |
| 1462 | 1× | 38.4% / 3.5% | 87.9% | 93 / 174 | 0.8% / 9.3% | 181 / 204 |
| 1462 | 2× | 34.7% / 2.9% | 90.1% | 33 / 67 | 1.2% / 12.3% | 73 / 95 |
| 1462 | 4× | 42.6% / 4.5% | 88.4% | 16 / 32 | 2.0% / 25.3% | 36 / 53 |
| 1462 | 8× | 49.1% / 6.8% | 87.4% | 4 / 12 | 5.1% / 48.7% | 12 / 26 |
| 1462 | 16× | 49.1% / 12.9% | 87.5% | 0 / 6 | 11.4% / 74.8% | 4 / 10 |

A large starting interval touching the name became more common
while exposure of every individual letter became rare. At 8×,
Key32 exposed an entire spelling at once in only 27 and 26
stories, despite winning 164 and 175. Complete exposure within
one head is therefore unnecessary for most of these successes.
Part of the name, a pooled sibling, other heads and earlier
layers can all carry evidence. This test does not distinguish
their contributions.

## Work on the scored queries

Report mean active / padded key comparisons and splits per head
across starts. Each split scores both children. Shifted and
unshifted policies used identical path lengths and comparison
counts per query and head. Packing supports a maximum of six
splits per path at 1×, plus one per additional averaging level.

| Factor | Base dots | Key4 dots | Splits | Key32 dots | Splits |
|---|---|---|---|---|---|
| 1× | 1297.6 / 1336.3 | 1309.3 / 1384.3 | 5.9 | 1402.9 / 1720.3 | 52.6 |
| 2× | 930.1 / 956.7 | 945.8 / 1012.7 | 7.8 | 1061.6 / 1404.7 | 65.7 |
| 4× | 746.4 / 769.2 | 770.5 / 833.2 | 12.0 | 946.4 / 1281.2 | 100.0 |
| 8× | 654.5 / 676.7 | 686.7 / 748.7 | 16.1 | 923.0 / 1252.7 | 134.2 |
| 16× | 608.6 / 630.7 | 648.9 / 710.7 | 20.2 | 957.1 / 1270.7 | 174.2 |

One useful comparison emerged at nearly equal active work.
Key4 at 2× and Key32 at 4× averaged about 946 comparisons per
head. At 4×, Key32 won seven and 12 more pairs, with about 27% more
padded work. At 8×, Key32 spent fewer active comparisons than
at 4× but won fewer stories. At 16× the extra descent steps
raised its cost again. All original subnodes remain stored.
These counts exclude archive construction, selection and
indexing and cannot establish runtime or memory savings.

## Verification and limits

All 8,192 Base, Key4, Shift4 and Key32 spelling scores at 1×
matched F242 exactly and all paired preferences agreed.
Every initial partition covered the causal
prefix exactly and respected the local window. The 400 pilot
attention checks against explicit FP64 differed by at most
0.000000444. Future edits left earlier logits unchanged.
Independent pilot reductions agreed within 1.26 × 10⁻¹³ bits.
Freshly loaded models with alternative score reductions
reproduced all 51,200 scores within 0.000001.
The CPU audit checked costs, outcomes and paired intervals.

The prompts and weights are fixed. Increasing the factor also
changes how many entries compete for a start, which other
tokens stay grouped and how softmax weights are distributed.
The experiment cannot attribute the decline solely to weaker
mean keys. A useful next test would fix a padded budget and
compare a few independent descents with reopening both children
when their scores are close. Report gains and newly lost pairs.
The closed exam stayed sealed.

## Reproduce

Use the topic Python environment, set `CACHE` to the absolute
F146 stream path and provide the archived F157 and F242 folders
listed in the [Makefile](Makefile). From this directory run the
tests and preflight with a fresh output folder. Check admission
before running the two subsequent commands. The combined GPU
time limit is ten minutes.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

```sh
make run verify
```
