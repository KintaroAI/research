# F519 · Four trees offered 33 possible wins and the reader got 24

**Negative for the benefit of multiple trees.**
[Plan](../tasks/00507-recsa-diversity.md) · [Checks](../tasks/00507-recsa-diversity.json)
· [Search](../dev/recsa_diversity_search.py) · [Reader](../dev/recsa_diversity.py)
· [Measures](../dev/recsa_diversity_metrics.py) · [Tests](../dev/test_recsa_diversity.py)
· [Search audit](../dev/audit519_search.py) · [Outcome audit](../dev/audit519.py)
· Source `d21a7ee9` · Tag `exp/00519`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00519/001_diversity/verified.json)

At **280 actual comparisons per question**, one wider content
tree solved 24 interrupted pairs, two trees solved 23 and four
solved 24. Choosing the strongest locator match discarded six
possible wins with two trees and nine with four. A single tree
also reached more distinct addresses and required less memory.
It is the simplest choice at this budget.

## The decision a reader could actually make

[F515](../00515-recsa-closer/README.md) solved 19 interrupted
stories each with content and shuffled trees. Only ten wins
overlapped. Could we use that diversity to choose one address?

Keep the frozen [F441 locator](../00441-recsa-locate/README.md)
and [F444 search vectors](../00444-recsa-index/README.md).
The locator scores capitalized words at least 512 IDs behind
the question, comparing the masked neighborhood around each
mention with the last 32 visible IDs. The two name edits give
identical search inputs. The model receives the question time,
with no hint about the correct address, answer or placement.

All 128 stories appear twice at 16K. **Gap** inserts 15,360
wordpieces between the two mentions. **Lead** puts that text
before both. A strict win requires preferring A over B after
seeing A and B over A after seeing B. First counts correct
first choices among all 10,000 wordpieces on 256 prompts.
Both counts pairs where both edits win those choices.

At the question the frozen [Age4 reader](../00506-recsa-aging/README.md)
opens one aligned group of eight containing the winning mention.
In each head and layer it replaces the corresponding older
mean with these eight exact items, whose key positions start
128 before the question. The remaining details in that mean
lose this direct path. Prior mass stays eight. A choice
already in the exact band leaves the reader unchanged.

## How the scores are matched

Use the same binary index design with three ways of spending
280 comparisons per question.

* **One** uses content splits and a beam of 16.
* **Two** uses content splits and one shuffled order, beam
  eight each. The shuffle matches F444 Gap's seed, used
  unchanged for Lead.
* **Four** also includes chronological order and a second
  fixed shuffle. Each beam has width four.

At 535–773 eligible mentions all trees have ten levels.
Equal total beam width alone gives different costs. The
worst case for one beam of four is 70 scores, two in the
first level, four in the second and up to eight in each
of the remaining eight. Use that bound four times. Each
tree first runs its regular beam. Spend the balance of its
allocation on the deepest rejected parents, breaking ties
by higher stored score, then leftmost position. Score children
left to right, stopping at the exact budget. This allocates
more revisits to a single tree because it pays for the initial
levels once.

Each tree nominates its highest-scoring visited leaf.
The largest of those same scores wins, with ties going to
the earlier mention and then the earlier tree. No knowledge
of reader answers enters this choice. Single-child visits
and repeated work across trees each cost a score. The number
of distinct leaves can differ despite matching total scores.

## Actual answers

| Policy | Gap hits /128 | Gap wins | First /256 | Both /128 | Same Scan wins /27 | Lead wins /128 | Same intact /83 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Age4 | — | 0 | 18 | 0 | 0 | 83 | 83 |
| Original Group | 32 | 19 | 35 | 7 | 17 | 79 | 76 |
| Original Shuffle | 30 | 19 | 34 | 7 | 13 | 77 | 76 |
| One | 39 | 24 | 41 | 9 | 22 | 80 | 76 |
| Two | 37 | 23 | 40 | 9 | 21 | 81 | 77 |
| Four | 34 | 24 | 39 | 10 | 23 | 80 | 77 |
| Scan | 42 | 27 | 41 | 10 | 27 | 80 | 77 |

First and Both are for Gap. Compared with One, Two gained
three strict wins and lost four, a net −1 [−6, 4]. Four gained
three and lost three, net 0 [−5, 5]. Neither passed the
positive gain test. Against Original Group the differences
were +5 [0, 10], +4 [0, 9] and +5 [−1, 12]. All were
inconclusive. Intervals are 95% paired percentiles from
5,000 whole-story resamples, seed 5191.

All three cleared ten extra wins over Age4 with positive
lower bounds and kept at least 75 of its 83 intact wins.
Lead lost seven, six and six of the original wins and added
four, four and three. The correct mention was already local in
every Lead case and ineligible for remote search. Only one
selected proposal fell inside the exact band, for Four on Lead.
One and Four met the separate 80% overlap test for Scan at
less than half its query comparisons. Two missed by one story.

## Where correct addresses went

Each row tracks the correct aligned group on the same 128
interrupted stories. All were eligible. Visited means a final
leaf in the group was scored. Offered means at least one
component nominated it. The last three columns restrict those
events to the 90 stories solved with the supplied group in
[F511](../00511-recsa-fixedage/README.md).

| Search | Visited | Offered | Selected | Selected but unsolved | Solvable visited | Possible wins among nominees | Actual wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| One | 84 | 39 | 39 | 15 | 59 | 24 | 24 |
| Two | 81 | 46 | 37 | 14 | 56 | 29 | 23 |
| Four | 67 | 46 | 34 | 10 | 46 | 33 | 24 |

Every hit produced exactly the supplied-address scores and first
choices. No miss won. Extra diagnostic reads verified that a
perfect choice among the component outputs could solve 29 and 33.
Two picked content 107 times and shuffle 21 times. Four picked
content, shuffle, time and the second shuffle 66, 20, 30 and
12 times. The extra choices had potential, but the direct score
was an imperfect selector.

Even exhaustive ranking missed 86 correct groups including 63
solvable stories. One, Two and Four visited Scan's own winning
group 113, 108 and 104 times, selecting it 113, 105 and 103
times. The counts can differ when a different mention in the
same group was reached. Of Scan's 42 correct groups, the trees
missed five, seven and nine. They separately found two, two and
one correct groups missed by Scan.

## Search costs and limits

| Gap search | Ordinary beam scores | Visits to correct group before revisits | Hits before revisits | Final scores | Terminal scores | Distinct mentions | Distinct groups | Mean index MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One | 26,913 | 70 | 39 | 35,840 | 8,590 | 8,590 | 7,822 | 1.64 |
| Two | 30,792 | 72 | 37 | 35,840 | 6,428 | 5,886 | 5,569 | 3.28 |
| Four | 34,380 | 64 | 33 | 35,840 | 4,096 | 3,461 | 3,258 | 6.57 |

Reopening rejected nodes increased coverage more than successful
selection. Each method used 35,840 scores per placement, 43.86%
of 81,706 for Scan on Gap and 43.78% of 81,858 on Lead. Original
Group used just 15,384 and 15,409. On Lead, ordinary beam scores
were 26,941, 30,834 and 34,400. Distinct groups reached were
7,832, 5,644 and 3,225. Mean index size stayed within 0.01 MiB
of Gap in each case.

The index counts child arrays, float64 vectors and row indices
for each policy in isolation. It excludes model weights, original
inputs, heap and workspace. Rebuilding per visible prefix costs
order m log m per tree for m eligible mentions and fixed dimension.
This implementation recomputes normalized means over descendants
at every depth. The score budget excludes building, embedding,
heap operations and the reader. Evaluating all three policies took
1,536 reader prompts per pass. Separately reading all seven component
choices took 3,584 more, in addition to baseline checks. The
experiment measures retrieval work at one size. It establishes
neither streaming speed nor generalization to new stories.

Run the [Makefile](Makefile) with a fresh OUT, the listed archives
and F146 cache. Use `make test preflight`, inspect and admit, then
`make run verify`. On a shared RTX 4090, both original tree arms
reproduced F515 answers and first choices. F444 rankings, costs
and full-scan aligned blocks matched. Maximum scan score error was
below 8.11 × 10⁻⁸. A preliminary synthetic check found a near-tie
sensitive to floating-point summation with float64 input keys.
The actual archived inputs and final fixtures use float32 keys.
Independent CPU reconstruction of every tested search and outcome,
fresh replay and both development suites passed.

Prefer testing a better locator or a selector over already visited
leaves before paying for more indexes. The single-tree search reached
59 potentially solvable groups, but the locator chose only 24.
