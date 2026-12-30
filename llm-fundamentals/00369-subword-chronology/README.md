# F369 · An ordinary reader also struggles across a gap

**Complete · Primary screen passed** · [Plan](../tasks/00357-subword-chronology.md)
· [Setup](../tasks/00357-subword-chronology.json) · [Reader](../dev/subword_model.py)
· [Scoring](../dev/subword_chronology.py) · [Order selection](../dev/chronology_probe.py)
· [Tests](../dev/test_subword_chronology.py) · [CPU audit](../dev/audit369.py)
· [Explore the choices](../dev/tree_memory_browser/README.md)

**The dense language model recovered 8,075 of 8,192 touching
orders. With 16 subwords missing at each join it recovered 924.**
Counting only the last twelve predictions within each piece gave
1,217 correct orders across gaps, but hurt on touching pieces.

## The same evidence in 24 possible orders

Use the exact [F359](../00359-subword-ordering/README.md) inputs,
four shuffled fragments of 16 subwords each. Split uses two vectors
per fragment and estimates past and future from each independently.
Use its student alone to supply targets. The frozen
[F258](../00258-subword-dense/README.md) reader sees the original
text. It assigns a cost in bits to each ID given its predecessors.
The first ID uses the smoothed training frequencies. Read each
candidate arrangement as one uninterrupted sequence. Pick the
least expensive. The reader has no signal for what is missing.

| Scoring | Touching | Gap of 16 | Sentence openings |
|---|---:|---:|---:|
| Chance | 4.17% | 4.17% | 4.17% |
| Split, student targets | 56.63% | 6.18% | 8.77% |
| Dense, Full | **98.57%** | 11.28% | **20.35%** |
| Boundary, first four costs per fragment | 97.35% | 6.46% | 11.65% |
| Inside, last twelve costs per fragment | 67.96% | **14.86%** | 19.98% |
| Pairs, just the previous piece for history | 97.07% | 12.04% | 19.03% |
| PairsInside, shorter history and last twelve | 53.58% | 13.49% | 18.45% |

The first two columns each use 8,192 stories. Sentence openings
uses 6,291 eligible stories. All these scores count exact orders.
Several orders could make sense. Only the original counts. Reading
all or part of each fragment's costs always leaves the same words
in context. Pairs reuses the scores for the second fragment in
the runs where the desired transition appears first. All five
methods had zero ties. Every arrangement tied under unigram prices.

## What the boundary tells us

With gaps, Full reached **11.28% [10.60, 11.95]** and 33.74% of
links, above the 10% and 30% floors. Full beat Split by 5.10
points [4.31, 5.90], passing the three-point requirement. It
also cleared the 45% touching control. On sentence openings the
gain over Split was 11.57 points [10.40, 12.73]. Intervals use
5,000 paired draws by story for differences. The no-gap and
gapped panels use different text positions within the same stories.

| Full | Correct links | Pairwise order | First piece | Last piece |
|---|---:|---:|---:|---:|
| Touching | 99.45% | 99.23% | 98.60% | 98.68% |
| Gap | 33.74% | 58.91% | 37.17% | 33.89% |
| Sentence openings | 44.39% | 63.77% | 45.51% | 38.26% |

When the original joins are missing, Inside gained 3.58 points
[2.71, 4.42] over Full. When the pieces touch, it lost 30.62
points [29.63, 31.60]. A good story order can have a locally
implausible join after a deletion. Try forecasting representations
that give the later words more influence in the gapped condition.
The alternate scores are diagnostic and do not select a new model.

The dense model gets the full text and evaluates 24 possibilities.
The tree reuses four independent summaries. The objectives, inputs,
training exposure and work differ. This comparison cannot assign
the gap to compression alone. Even Full misses most separated
orders. Neither model reconstructs the hidden words in this test.

## Verify

Use dc662667 and the original 4090. The first setup on the 3090
gave 99.658% agreement on F258's 8,192 predictions and .01247
bits mean absolute difference. This failed both gates. We stopped
there, logged a hardware correction in 0986b72d and repeated
qualification without changing the gates. The 4090 reproduced
all 8,192 and gave zero cost difference. No fitting or exam access.

From this directory with archived DATA and a fresh OUT, run
`make test preflight`, check setup and admit, then `make run verify`.
Both dev suites and three local tests passed. All F359 panels
and Split choices reproduced. Model replay matched saved scores
and costs exactly. The CPU audit independently enumerated paths,
checked rankings, intervals and decisions. See
`~/data/research/llm-fundamentals/exp_00369/001_chronology/`.
