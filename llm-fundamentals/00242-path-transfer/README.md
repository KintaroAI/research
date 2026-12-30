# F242 · Can four paths transfer to new names hidden in pooled entries?

**Passed on unseen paired stories** · [Plan](../tasks/00230-path-transfer.md)
· [Search](../dev/path_attention.py) · [Study](../dev/path_transfer.py)
· [Tests](../dev/test_path_transfer.py) · [Independent audit](../dev/audit242.py)
· Source `36851c02` · `exp/00242`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00242/001_transfer/verified.json)

**Selecting four paths per head recovered 203 and 199 of 256
paired names.** The fixed tree solved 79 on each start. Displacing
the four starts at the same dot count gave 79 and 80. The gains
over both controls exceeded 46 percentage points on both starts.
All earlier name bytes were initially pooled for every scored
query in the fourth layer.

## What was hidden?

Use new, open TinyStories cases under the original
[F158](../00158-normalized-name/README.md) same-length name
rules. [F235](../00235-deep-names/README.md) stayed inconclusive
when Dense failed its minimum at gaps of 1,281 or more. This
separate test asks about 800–1,279 bytes. The earlier shard scan
included these stories, which had never served as name prompts.

Exclude 2,567,866 canonical documents including
the original training shards, data01, data24 and previous F235
stories. Exclude all F158, F228 and F235 masked templates and
pilots. Scan data25 through data29
in shard and source order. Use 256 unique stories plus eight
pilots. The report gaps were 800–1,274 intervening bytes,
median 914. Use open report material as
prefixes. Prior occurrences of one or both candidate words
remain in 150 prefixes.

Place the first answer query at byte 4,097–8,020 in an
8,192-byte prompt, with 16 cases on each of 16 pages. Choose
pages with at most two unpooled blocks outside the four exact
predecessors. Restrict offsets before scoring so that **all**
earlier spelling bytes stay pooled in layer four for **every**
answer byte. Checked groups contained 2–8 keys.
This condition rules out individual entries at the beginning
of the last read. Earlier layers and intervening positions
can still relay information.

## What the reader can do

Use both frozen [F157](../00157-story-normalized-long/README.md)
Dense checkpoints in FP32 on one RTX 4090. Compare full Dense
with five policies using [Recent](../00230-forest-frontier/README.md)
in the first three layers. No training or privileged addresses.

* Base uses the same Recent partition in layer four.
* Key4 follows [F236](../00236-forest-paths/README.md). Each
  head ranks pooled entries by query dot mean key. For the
  top four, score both children at each split, keep the sibling
  and follow the higher scoring child to an exact key. Recombine
  all terms in one softmax weighted by their represented counts.
* Shift4 uses [F239](../00239-path-fidelity/README.md) to move
  each of those starting choices by 64 entries within its
  128-entry node. Path lengths and dot counts stay fixed.
* Key32 opens 32 paths. Full uses every earlier key in the last
  layer. These two diagnostics cannot decide the primary result.

## Paired spelling

Evaluate both possible first names against both complete second
spellings. Each byte is scored from preceding logits conditional
on earlier bytes. Require strict preference for the match in
both versions to win. Reversed means both choices consistently
prefer the other name. Influence is the median half change in
log odds in bits. Correct and other bits average the two complete
spelling costs. Last columns split wins by gap.

| Seed | Reader | Wins | Reversed | Influence | Correct bits | Other bits | 800–1,023 | 1,024–1,279 |
|---|---|---|---|---|---|---|---|---|
| 1461 | Dense | 178 | 0 | 7.37 | 5.60 | 12.88 | 145 / 189 | 33 / 67 |
| 1461 | Base | 79 | 0 | 2.55 | 9.07 | 12.30 | 66 / 189 | 13 / 67 |
| 1461 | Key4 | 203 | 0 | 7.60 | 5.64 | 13.33 | 160 / 189 | 43 / 67 |
| 1461 | Shift4 | 79 | 0 | 2.57 | 9.06 | 12.29 | 66 / 189 | 13 / 67 |
| 1461 | Key32 | 197 | 0 | 7.62 | 5.50 | 13.13 | 154 / 189 | 43 / 67 |
| 1461 | Full | 178 | 0 | 6.87 | 5.61 | 12.46 | 144 / 189 | 34 / 67 |
| 1462 | Dense | 206 | 0 | 7.86 | 5.04 | 12.65 | 163 / 189 | 43 / 67 |
| 1462 | Base | 79 | 0 | 2.72 | 8.85 | 11.93 | 68 / 189 | 11 / 67 |
| 1462 | Key4 | 199 | 0 | 7.77 | 5.40 | 13.40 | 157 / 189 | 42 / 67 |
| 1462 | Shift4 | 80 | 0 | 2.72 | 8.84 | 11.92 | 69 / 189 | 11 / 67 |
| 1462 | Key32 | 201 | 0 | 7.67 | 5.38 | 13.27 | 158 / 189 | 43 / 67 |
| 1462 | Full | 186 | 0 | 6.95 | 5.59 | 12.59 | 151 / 189 | 35 / 67 |

Dense must win at least 128 pairs and have positive median
influence per start. Require positive Key4 influence, at least
80% of Dense's wins, and gains of at least five percentage
points over both Base and Shift4 with positive lower bounds.
Each start must pass separately. The intervals use 5,000
paired whole-story bootstrap draws with NumPy seed 242.
These are differences in percentage points for fixed weights.

| Seed | Reference | Shared | Won | Lost | Change in pp [95%] |
|---|---|---|---|---|---|
| 1461 | Base | 79 | 124 | 0 | +48.44 [+42.19, +54.69] |
| 1461 | Shift4 | 79 | 124 | 0 | +48.44 [+42.19, +54.69] |
| 1461 | Dense | 173 | 30 | 5 | +9.77 [+5.47, +14.06] |
| 1461 | Full | 173 | 30 | 5 | +9.77 [+5.47, +14.45] |
| 1462 | Base | 78 | 121 | 1 | +46.88 [+40.62, +53.12] |
| 1462 | Shift4 | 79 | 120 | 1 | +46.48 [+40.23, +52.73] |
| 1462 | Dense | 178 | 21 | 28 | -2.73 [-8.20, +2.34] |
| 1462 | Full | 177 | 22 | 9 | +5.08 [+0.78, +9.38] |

Key4 gained 124 pairs over Base without losing any on 1461.
On 1462 it gained 121 and lost one. The lower interval bounds
were all above 40 percentage points against both controls.
Dense set minimum Key4 counts of 143 and 165. Key4 exceeded
Dense on one start and trailed it by seven stories on the other.
Dense spent fewer bits on average on the correct name on
both starts. Paired preference and probability of the right
answer measure different properties.

Key32 got six fewer pairs than Key4 on 1461 and two more on
1462. Full, despite accessing all individual keys at layer four,
won fewer pairs than Key4 on both. These last-layer reads
can assign different weights to distractors.
This result does not isolate the reason for the difference.

## Cost and coverage

Average per head over 3,468 scored byte predictions per
start. Dots count active key comparisons including both children
for each split. Padded dots include unused space in each batch.
Values count entries passed to the final weighted sum. First and
Ever count stories in which at least one head exposed the entire
first name as individual entries before the first answer byte or
at any answer byte in at least one presentation.

| Seed | Reader | Splits | Dots | Padded dots | Values | First | Ever |
|---|---|---|---|---|---|---|---|
| 1461 | Base | 0.00 | 1297.60 | 1336.31 | 1297.60 | 0 | 0 |
| 1461 | Key4 | 5.77 | 1309.14 | 1384.31 | 1303.37 | 90 | 173 |
| 1461 | Shift4 | 5.77 | 1309.14 | 1384.31 | 1303.37 | 1 | 5 |
| 1461 | Key32 | 51.27 | 1400.15 | 1720.31 | 1348.88 | 177 | 203 |
| 1461 | Full | 0.00 | 5947.83 | 6779.95 | 5947.83 | 256 | 256 |
| 1462 | Base | 0.00 | 1297.60 | 1336.31 | 1297.60 | 0 | 0 |
| 1462 | Key4 | 5.95 | 1309.51 | 1384.31 | 1303.56 | 93 | 174 |
| 1462 | Shift4 | 5.95 | 1309.51 | 1384.31 | 1303.56 | 2 | 5 |
| 1462 | Key32 | 53.98 | 1405.56 | 1720.31 | 1351.58 | 181 | 204 |
| 1462 | Full | 0.00 | 5947.83 | 6779.95 | 5947.83 | 256 | 256 |

Key4 used about 12 extra active dot products per head above
Base on average, under 1% more, plus sorting, indexing and
dependent reads. The implementation padded for six levels, or
48 extra dots per head. These counts describe only requested
final-layer positions. They cannot establish prompt or decoding
speed.

As a descriptive check, Key4 still won 52 and 57 pairs in
stories where no single head ever exposed the whole earlier
name at once. That includes 43 and 47 wins Base missed. A head
may use part of the name or information relayed by other positions.
The coverage diagnostic cannot tell which route carried the signal.

## Verification and limits

Confirm document and shard identity, independently reconstruct
every packed prompt and check interval coverage before scoring.
Oracle, reversed and fixed-bias controls passed. The Base and
Full pilot differences against native spelling scores were
about 0.000025 and 0.000023 bits. Raw FP64 attention
checks differed by at most 0.000000551. Future edits left
earlier logits unchanged and visible edits changed logits by
at least 16.44. Reloaded weights and alternative
CPU reductions reproduced all 12,288 scores within
0.000001. An independent CPU audit confirmed counts, budgets,
resampled intervals and both decisions.

These open cases use a narrow page pattern and eight candidate
pairs. Three pairs account for 218 of 256 stories. The first
letter began in a two-token group in 171 stories, a four-token
group in 84 and an eight-token group in only one. A useful next
test would deliberately vary group width at fixed gap and on
the same stories, retaining both matching and displaced controls.
Performance on deeper compression, arbitrary vocabulary and
longer gaps remains open. The closed exam stayed sealed.

## Reproduce

Use the topic Python environment, original TinyStories JSON,
F146 byte stream cache and archived dependencies in the
[Makefile](Makefile). Set `CACHE` to the absolute cache path.
Choose an empty output folder and check the admission results
before comparing.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

```sh
make run verify
```
