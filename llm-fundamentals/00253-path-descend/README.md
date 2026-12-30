# F253 · Can we stop searching outside the first 32 groups?

**Passed** · [Plan](../tasks/00241-path-descend.md)
· [Reader](../dev/path_descend.py) · [Tests](../dev/test_path_descend.py)
· [Recount](../dev/audit253.py) · Source `32d8d8f5` · `exp/00253`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00253/001_descend/verified.json)

**Ranking only the descendants of the first 32 choices
preserved every paired decision at both widths.** The number
of entries passed to ranking fell by about 85.5%. Restricting
the queue to just the newest children missed the accuracy
margin. This measures work and decisions. It leaves the
speed of a fused implementation open.

## What the queue contains

Keep [F250](../00250-path-order/README.md)'s eight rounds.
The first opens the 32 strongest pooled means per query per
head by unweighted dot product. The following rounds allow
32, 16, 16, 8, 8, 8 and 8 splits. Every unsplit entry votes,
including those excluded from future selection. Apply log
multiplicities in the final softmax. The causal current block
and four complete previous blocks remain exact in layer four.

* **Broad** ranks all pooled entries in the entire cover
  again every round, masking singleton keys.
* **Family** considers the remote part only in the first
  round. It keeps a queue of all descendants still in the
  cover, including siblings exposed several rounds earlier.
  After the first round, the array has 64, 96, 112, 128,
  136, 144 and 152 slots. Singletons stay masked.
* **Wave** only lets children from the immediately preceding
  round compete. If fewer pooled entries remain than the
  current budget, leave those splits unused. Retain the
  terminal votes and mask unused output slots.

Use the two frozen F157 starts on the 3090 in FP32. Preserve
all 256 paired [F242](../00242-path-transfer/README.md)
stories and both coarsest [F246](../00246-path-coarse/README.md)
settings. One initial remote node has 16 entries at 8× width
and eight at 16×. Score only answer queries in the fourth layer.
Earlier layers use Recent. No arm receives an earlier location.

## Accuracy and ranking work

A pair wins only if swapping the earlier name reverses the
reader's preference between two entire spellings in the right
direction. Gains and losses count changes relative to Broad.
Cost is mean bits per matching spelling. Brackets give the 95%
paired bootstrap interval for the difference in that cost,
resampling whole stories 5,000 times. Each result uses the
same 256 stories.

| Start | Width | Queue | Wins | Gained / lost | Cost | Extra bits [95%] |
|---|---|---|---|---|---|---|
| 1461 | 8× | Broad | 199 | 0 / 0 | 5.5622 | 0.0000 [0.0000, 0.0000] |
| 1461 | 8× | Family | 199 | 0 / 0 | 5.5622 | 0.0000 [0.0000, 0.0000] |
| 1461 | 8× | Wave | 194 | 1 / 6 | 5.6216 | 0.0594 [0.0018, 0.1336] |
| 1461 | 16× | Broad | 190 | 0 / 0 | 5.7096 | 0.0000 [0.0000, 0.0000] |
| 1461 | 16× | Family | 190 | 0 / 0 | 5.7096 | 0.0000 [0.0000, 0.0000] |
| 1461 | 16× | Wave | 187 | 0 / 3 | 5.7724 | 0.0628 [0.0089, 0.1288] |
| 1462 | 8× | Broad | 204 | 0 / 0 | 5.4286 | 0.0000 [0.0000, 0.0000] |
| 1462 | 8× | Family | 204 | 0 / 0 | 5.4286 | 0.0000 [0.0000, 0.0000] |
| 1462 | 8× | Wave | 198 | 0 / 6 | 5.5095 | 0.0809 [0.0118, 0.1738] |
| 1462 | 16× | Broad | 197 | 0 / 0 | 5.5869 | 0.0000 [0.0000, 0.0000] |
| 1462 | 16× | Family | 197 | 0 / 0 | 5.5869 | 0.0000 [0.0000, 0.0000] |
| 1462 | 16× | Wave | 196 | 1 / 2 | 5.6539 | 0.0670 [0.0008, 0.1592] |

Average work per scored head and query follows. Full is the
fraction using all 128 splits. Ranking counts all slots passed
to selection. Votes include padding.

| Start | Width | Queue | Full | Splits | Dots | Padded dots | Votes | Ranked | Share of Broad |
|---|---|---|---|---|---|---|---|---|---|
| 1461 | 8× | Broad | 100.00% | 128.00 | 910.54 | 932.69 | 804.69 | 6437.50 | 100.00% |
| 1461 | 8× | Family | 100.00% | 128.00 | 910.54 | 932.69 | 804.69 | 927.10 | 14.40% |
| 1461 | 8× | Wave | 0.15% | 101.14 | 856.81 | 932.69 | 804.69 | 335.10 | 5.21% |
| 1461 | 16× | Broad | 100.00% | 128.00 | 864.61 | 886.72 | 758.72 | 6069.72 | 100.00% |
| 1461 | 16× | Family | 100.00% | 128.00 | 864.61 | 886.72 | 758.72 | 879.55 | 14.49% |
| 1461 | 16× | Wave | 1.68% | 109.22 | 827.05 | 886.72 | 758.72 | 287.55 | 4.74% |
| 1462 | 8× | Broad | 100.00% | 128.00 | 910.54 | 932.69 | 804.69 | 6437.50 | 100.00% |
| 1462 | 8× | Family | 100.00% | 128.00 | 910.54 | 932.69 | 804.69 | 927.10 | 14.40% |
| 1462 | 8× | Wave | 0.80% | 103.10 | 860.75 | 932.69 | 804.69 | 335.10 | 5.21% |
| 1462 | 16× | Broad | 100.00% | 128.00 | 864.61 | 886.72 | 758.72 | 6069.72 | 100.00% |
| 1462 | 16× | Family | 100.00% | 128.00 | 864.61 | 886.72 | 758.72 | 879.55 | 14.49% |
| 1462 | 16× | Wave | 3.12% | 110.23 | 829.08 | 886.72 | 758.72 | 287.55 | 4.74% |

## What can we discard?

After the first round we can stop ranking the unchosen
subtrees on these examples. Keeping the siblings of earlier
choices matters. Wave saves more ranking work but spends
fewer splits and loses more than the allowed 0.01 bits on
every comparison. Its loss could reflect either factor.

Family passes every registered condition, including a cap
of two changed pairs and one fifth as many ranking slots as
Broad. Part of this saving comes from skipping masked exact
entries even in round one. The reduction applies to the
input of the ranking operation. Family retains the same
number of dot products and vote slots. The first selection
still reads all remote summaries, and a relevant detail can
remain hidden if its group scores poorly. The experiment
does not measure latency, ordinary text or a complete prompt.

## Verification

The reference reproduced 4,096 F250 spelling scores exactly
and agreed on all 1,024 decisions. Eight future edits left the
tested outputs unchanged. The smallest maximum logit change
from a visible edit was 10.94. All 96 direct FP64 reads agreed
within 0.000000274 and all 5,568 budget checks passed. A fresh
process checked the spelling scores within 0.000001 bits before
reusing the saved floats. A separate CPU recount checked the
decision. Three unit tests and the shared suite passed. No
learning or closed exam.

From this directory with the topic environment, archived
inputs in the [Makefile](Makefile) and CACHE set to the
absolute F146 cache location, run

```sh
export CUDA_VISIBLE_DEVICES=0 OUT=$(mktemp -d)
make test preflight
```

Check the [admission limits](../tasks/00241-path-descend.json)
before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
