# F390 · Can two levels cooperate when the grouping itself is missing?

**Negative. The short-fragment specialist did best.**
[Plan](../tasks/00378-subword-reassemble.md) · [Gates](../tasks/00378-subword-reassemble.json)
· [Reader](../dev/subword_reassemble.py) · [Scoring](../dev/reassemble_probe.py)
· [Tests](../dev/test_subword_reassemble.py) · [Recount](../dev/audit390.py)

**The child specialist recovered 881 of 3,840 shuffled sequences
of eight touching fragments exactly.** On a tree trained at both
levels, adding forecasts between possible parent groupings repaired
172 orders but broke 209. Across gaps of 16 subwords no method
recovered more than three complete orders.

## Try every possible grouping

Take the frozen Child and Both writers from
[F373](../00373-subword-scales/README.md). Use 3,840 stories
from [F386](../00386-subword-confirm/README.md). Shuffle eight
16-ID fragments per story. Give the reader only the independently
encoded FP16 messages. With Both, form all 56 possible ordered
pairs from the stored messages using the next merge. Predict which
pair could follow which among 1,680 links with distinct pieces.

For the sequence ABCDEFGH, **Low** adds seven child joins. **High**
adds five parent transitions, AB to CD, BC to DE and so on.
**Together** replaces each of the five interior child joins with
the average of its child and parent scores. **Aligned** averages
only across the three boundaries between disjoint pairs.
**Displaced** uses another story's parent scores for Together.
**Child** scores only child joins with the specialist. The other
five methods share the two-level writer and identical inputs.
No fitting or true groupings were supplied.

## Touching passages

| Method | All eight right | Exact | Correct links | Pairwise order |
|---|---:|---:|---:|---:|
| Child | 881 | 22.94% | 68.25% | 70.03% |
| Low | 583 | 15.18% | 61.92% | 66.07% |
| High | 42 | 1.09% | 37.94% | 59.37% |
| Together | 546 | 14.22% | 61.18% | 65.86% |
| Aligned | 567 | 14.77% | 61.51% | 66.24% |
| Displaced | 233 | 6.07% | 52.73% | 59.11% |

Together lost 0.96 points [−1.98, +0.05] versus Low, missing
the required two-point gain. Real parent suggestions beat
displaced ones by 8.15 [7.03, 9.30] points. This establishes
that the scores depend on the story. It gives little reason to
add them at the proposed weights. Against Child the loss was
8.72 [7.47, 9.95] points. These 95% intervals use 5,000 paired
resamples by story.

## Sixteen missing at every join

| Method | All eight right | Correct links | Pairwise order |
|---|---:|---:|---:|
| Child | 0 | 16.09% | 52.30% |
| Low | 1 | 15.60% | 52.70% |
| High | 3 | 13.84% | 56.72% |
| Together | 3 | 15.56% | 54.69% |
| Aligned | 2 | 15.43% | 53.81% |
| Displaced | 2 | 14.83% | 51.43% |

Chance is 1 in 40,320 for exact order, 12.5% for directed links
and 50% for precedence. Recovering the original order penalizes
other plausible arrangements. The middle 128 IDs supplied the
touching questions. The interrupted questions used a wider span.

The starting 16-ID messages were intact in at least 30,712 of
30,720 cases per writer and placement. These are useful checks
on information loss, but neither writer practiced treating
arbitrary juxtapositions as parents. The forecast scores can
repeat a local cue or favor a plausible but invented join.
The F373 direct parent result used real contiguous parents.

## Cost and verification

Each question evaluates all 40,320 permutations for each
method. We round each directed edge to a millionth and choose
the first maximizing permutation in presentation order. There
were no ties on touching stories. This is an exhaustive check
of the proposed score, unsuitable for a large tree.

Use `b5f920be` on GPU 0 with archived DATA and fresh OUT.
Run `make test preflight`, check setup and admit, then
`make run verify`. The original short scores, message isolation
and exact replay checks passed. An independent CPU implementation
reconstructed every path and repeated the decisions and intervals.
Both dev suites passed. The archive is
`~/data/research/llm-fundamentals/exp_00390/001_reassemble/`.
