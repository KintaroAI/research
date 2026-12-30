# F250 · When should the reader open more branches?

**Passed** · [Plan](../tasks/00238-path-order.md)
· [Code](../dev/path_order.py) · [Tests](../dev/test_path_order.py)
· [Independent recount](../dev/audit250.py) · Source `0f05eb42`
· `exp/00250` · [Verified data](/home/user/data/research/llm-fundamentals/exp_00250/001_order/verified.json)

**At the same 128 splits per head and query, opening more
branches early recovered 199 and 204 of 256 paired names.
Opening more late recovered 182 and 189.** This is the
registered eightfold pooling test. Even at sixteen times the
initial group width, the early schedule still got 190 and 197.
The same readers without extra pooling scored 203 and 199
with the simpler Key4 rule in [F242](../00242-path-transfer/README.md).

## The reader can follow both children

The older [F246](../00246-path-coarse/README.md) search
committed to one path from each selected parent. It kept each
sibling in the answer, but could never reopen that sibling.
Here either child can win in the next round. Parents that
have yet to open can also compete. Reuse old key scores.
Select the highest unweighted dot products among pooled entries.
Split the selected entries, retaining both children in place of
their parent. Use one final softmax with log multiplicities.

Keep the first three layers fixed to Recent on both original
F157 starts. In layer four keep the current causal block and
four previous blocks exact. Replace each older node's 128
means with 32, 16 or 8 means. Use the same original keys,
position codes and [F242](../00242-path-transfer/README.md)
questions in every condition. No arm gets an earlier address.

| Schedule | Splits per round | Selection |
|---|---|---|
| Broad | 32, 32, 16, 16, 8, 8, 8, 8 | Highest scores |
| Late | 8, 8, 8, 8, 16, 16, 32, 32 | Highest scores |
| Even | 16, 16, 16, 16, 16, 16, 16, 16 | Highest scores |
| Reverse | 32, 32, 16, 16, 8, 8, 8, 8 | Lowest scores |

## How much detail returned?

Use both full spelling preferences per story. Report strict wins
out of 256. Each story has four versions and 800–1,279 bytes
between the two occurrences. Exposure counts stories where
at least one Broad head saw the entire first name as single
keys at any answer query in any version. Key32 is F246's
unequal-cost reference. It uses the same initial pools.

| Start | Width | Broad | Late | Even | Reverse | Key32 | Broad exposure | Matching name bits |
|---|---|---|---|---|---|---|---|---|
| 1461 | 4× | 199 | 194 | 198 | 8 | 178 | 254 | 5.48 |
| 1461 | **8×** | **199** | 182 | 189 | 2 | 164 | 250 | 5.56 |
| 1461 | 16× | 190 | 164 | 185 | 1 | 145 | 242 | 5.71 |
| 1462 | 4× | 204 | 198 | 202 | 13 | 185 | 253 | 5.39 |
| 1462 | **8×** | **204** | 189 | 192 | 10 | 175 | 253 | 5.43 |
| 1462 | 16× | 197 | 167 | 188 | 4 | 151 | 248 | 5.59 |

At 8×, median half-shifts of spelling log odds were 7.89 and
7.92 bits for Broad. Both starts cleared the 163 and 165 win
floors. Against Late it gained 20 and lost three pairs, then
gained 17 and lost two. The net gains in percentage points
were 6.64 [3.13, 10.55] and 5.86 [2.73, 9.38]. Against
Reverse the gains were 76.95 [71.88, 82.03] and 75.78
[70.31, 80.86]. All four lower bounds exceed zero. These
are 95% intervals from 5,000 paired whole-story draws with
NumPy seed 250. No secondary comparisons enter the decision.

At 8× Key32 completely exposed the earlier spelling in just
27 and 26 stories under the same definition. Multiple related
children can now receive further attention. The contrast to
Late isolates the schedule. The contrast to Key32 changes
both the allocation rule and the total number of splits.

## Cost and limitations

All arms made 128 legal splits per query and head and added
256 new key scores. The current code masks singleton keys
during ranking and scans a padded array in each of eight
rounds. Each split gathers an address and level, scores both
child keys, replaces one slot and appends another. At the
end it gathers one value per padded output slot. The table
averages work per last-layer head and answer query. Ranking
inputs count scalar array entries presented to selection.
They do not specify GPU instructions or sort comparisons.

| Initial width | Live dots | Padded dots | Ranking inputs | Padded value slots | Broad initial entries split |
|---|---|---|---|---|---|
| 4× | 1,002.41 | 1,025.20 | 7,177.61 | 897.20 | 32.96 / 32.85 |
| 8× | 910.54 | 932.69 | 6,437.50 | 804.69 | 32.00 / 32.00 |
| 16× | 864.61 | 886.72 | 6,069.72 | 758.72 | 32.00 / 32.00 |

At 8× the reader can reallocate most of its budget inside
the branches selected in the first round. A useful follow-up
would rank only those descendants and measure whether that
preserves decisions. Repeated ranking is expensive even with
a fixed dot budget. For eight rounds the candidate list is
logarithmic in context length. An eight-round reader cannot
reach an arbitrary leaf of a much deeper tree. This is an
answer-query experiment on open development inputs. It
does not establish prompt throughput or ordinary text quality.

## Checks and reproduction

Both FP32 starts ran on the RTX 3090. All 12,288 Base and
Key4 reference scores matched F246 within 0.000014 bits.
All 3,072 decisions agreed. Every initial cover matched.
All 11,136 pilot budgets passed. Direct FP64 errors were
below 0.00000048. Unseen edits did nothing. Visible edits
changed logits by more than ten in each maximum-error check.
A fresh process reproduced spelling scores with alternate
reductions within 0.000001 bits. An independent CPU recount
checked decisions, budgets and intervals. Unit and shared
tests passed. No training or closed exam.

Use the [archives](Makefile), the topic environment and
the original corpus. Set CACHE to the absolute F146 cache path.

```sh
export CUDA_VISIBLE_DEVICES=0 OUT=$(mktemp -d)
make test preflight
```

Check [admission](../tasks/00238-path-order.json) before running

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
