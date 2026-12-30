# F347 · Can late entries compete at fixed cost?

**Inconclusive · Overall retention bound missed** · [Plan](../tasks/00335-subword-entry.md)
· [Search](../dev/entry_beam.py) · [Metrics](../dev/entry_probe.py)
· [Runner](../dev/subword_entry.py) · [Tests](../dev/test_subword_entry.py)
· [Independent recount](../dev/audit347.py)

Protecting the best newcomer for three rounds lifted late recall from
**21.88% to 28.56%**. Overall recall fell by 0.82 percentage points.
The 95% paired interval allows a loss up to 1.09 points, beyond the
one-point limit. A simpler rule that favors the stronger of two
siblings reached **27.04%** late recall and **56.79%** overall.
It deserves its own test on fresh placements.

## Move the same records between young and old trees

Use the frozen [F341](../00341-subword-forest/README.md) view while
the final eight merges are pending. Its nine trees cover 128, 64,
32, 16, 8, 4, 2, 1 and 1 batches, each with 384 records. Rotate the
store to start at batch 0, 43, 85, 128, 171 or 213. Rebuild the nine
trees from their assigned ranges. The **six youngest trees** together
cover 32 batches in each rotation. These six windows are disjoint.
After a further half-turn, every one of these records belongs to the
oldest tree. The full-scan target and 768 queries stay fixed.

Plain search recovered 21.88% of the available top-ten mass in those
late windows and **66.78% for the same records when old**. The deficit
was 44.90 points (95% interval 42.55–47.24). Changing placement has a
large effect even when the passages and queries stay fixed. Entry
depth, tree size and the neighbors grouped together all change.

## Same score budget, different admissions

Expand both children of selected nodes, plus the first two children
of each tree entering at this height. Plain takes the best 16 scores
at each step. The other policies adjust the six youngest trees only.
Every protection consumes a regular place. **Three** protects each
entering tree's best candidate for its first three rounds. **One**
protects it for one round. **First** protects its first visited child
for three rounds regardless of score. **Gap** adds the positive
difference between a child and its sibling to the child's score for
that round, during the same three rounds. It reserves no places.

| Policy | Late recall | Same records when old | Overall recall | Late trees with a survivor after 1 / 3 / final rounds |
|---|---:|---:|---:|---:|
| Plain | 21.88% | 66.78% | 56.77% | 38.42 / 24.32 / 7.67% |
| Three | 28.56% | 65.01% | 55.94% | 100 / 100 / 9.46% |
| One | 23.74% | 66.38% | 56.50% | 100 / 26.80 / 8.03% |
| First | 23.80% | 64.73% | 55.14% | 100 / 100 / 8.11% |
| Gap | 27.04% | 66.15% | 56.79% | 71.20 / 45.53 / 9.23% |
| [F339](../00339-subword-indexscale/README.md) whole-bank grouping | 72.31% | 72.31% | 72.34% | — |

Even with three rounds of guaranteed survival, fewer than one in ten
late trees had a surviving branch at the end of a query, averaged over
all queries, trees and rotations. Survival alone says nothing about
whether a relevant item was present. Recall weights trees by the
full scan's available top-ten mass.

| Three minus control | Late change, points (95% interval) | Overall change, points (95% interval) |
|---|---:|---:|
| Plain | +6.69 (+5.80 to +7.65) | −0.82 (−1.09 to −0.56) |
| One | +4.82 (+3.92 to +5.74) | −0.56 (−0.74 to −0.37) |
| First | +4.77 (+3.75 to +5.78) | +0.81 (+0.64 to +0.97) |
| Gap | +1.52 (+0.76 to +2.30) | −0.85 (−1.02 to −0.67) |

The primary comparison required at least five points of improvement
over Plain, a gain over First, positive paired lower bounds on both,
and at most one point of overall loss including the lower bound.
Only that last interval failed. Gap was a diagnostic control.
Its observed gains over Plain were 5.17 late points and 0.03 overall.
The whole-bank grouping reference still has a large advantage.

## Where protection helped

| Late tree size in batches | Available mass | Plain | Three | Gap | Three on the same records when old |
|---:|---:|---:|---:|---:|---:|
| 16 | 2,687 | 27.69% | 26.94% | 27.80% | 63.34% |
| 8 | 1,383 | 20.39% | 25.67% | 25.52% | 66.96% |
| 4 | 851 | 10.46% | 28.32% | 22.09% | 63.69% |
| 2 | 359 | 16.16% | 31.48% | 28.69% | 67.41% |
| 1 | 246 | 15.45% | 50.00% | 35.77% | 68.70% |
| 1 | 202 | 20.79% | 39.60% | 34.65% | 70.79% |

The largest late tree contributed nearly half of all 5,728 available
hits and lost ground under Three. The smallest four trees gained
most. Some have little support. The youngest two are distinct
single-batch trees. The gain in pooled late recall had the same sign
in each of the six rotations.

Split credit for ties at the tenth position within 1e−9. Count the
shared mass of predicted and exact top tens. Pool the late numerator
and denominator separately. Average overall recall equally across
queries and rotations. Resample 48 galleries within orientation
5,000 times, keeping the same query's six placements together and
recomputing the ratios. These intervals condition on the reused
queries and one bank. The experiment measures search agreement and
does not test next-token prediction.

## Work and verification

Each forest search scored 382 parent messages and 48 packed keys.
That costs 393,472 message bytes, or 442,816 including positions
and uncached leaf dictionary references. The selection rules do
extra scalar work. Three and First inspect up to four eligible groups
per round. Three forced an average of 11.32 admissions outside the
ordinary top 16 across a query's 14 rounds, First forced 14.71 and
One forced 3.69. Gap raised 13.97 scores on average. These counts
do not measure serving time. Rebuilding all six placements was an
offline diagnostic.

Four tests and qualification passed. The unrotated forest reproduced
F341's stored positions, vectors, Plain paths and scores. Each of the
36 young groups had support, ranging from 18 to 557. A known late
winner survived only under Three and a damaged route lost it.
Replay matched byte for byte. The CPU recount independently checked
the forest summaries, candidate lists, budget, selections, exposure,
full-bank rankings, fractional metrics and paired intervals. The
closed exam stayed sealed.

Use NumPy 2.4.2 with the [archived inputs](Makefile). One CPU thread
was configured with a 12 GB address-space cap. The primary run used
1.42 GiB peak RSS.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00335-subword-entry.json) and
admit before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
