# F515 · The same selected words recovered 19 interrupted names at age 128

**Access and the age comparison passed. Content grouping missed.**

[Plan](../tasks/00503-recsa-closer.md) · [Checks](../tasks/00503-recsa-closer.json)
· [Runner](../dev/recsa_closer.py) · [Attention](../dev/recsa_deliver.py)
· [Tests](../dev/test_recsa_closer.py) · [CPU audit](../dev/audit515.py)
· Source `11db9a24` · Tag `exp/00515`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00515/001_closer/verified.json)

**Moving the same eight keys one block closer kept all eight
interrupted wins at age 256 and added 11 [5, 17].** Age4 and
the same address at its real positions each solved zero.
On intact stories Group kept 76 of the 83 Age4 wins, one
above the required 75. Shuffled grouping tied the content
tree with 19 interrupted wins.

[F511](../00511-recsa-fixedage/README.md)'s exploratory result
with a supplied correct address motivated this comparison
on the very same stories. The present method chooses an address
without knowing the right answer or where the earlier name
appears. This remains an exploratory comparison on reused
open data.

## The one change

Keep the [F512](../00512-recsa-relocate/README.md) proposals,
reader, interventions and paired 16K stories fixed. At the
specified question, start the eight keys' rotary slots 128
IDs before the query. This places the retrieved group at
apparent distances 121–128 instead of 249–256. Keep all eight
values and their order, all recent context and equal total
prior weight. Only the question's read changes in each layer.
If the chosen block is already local the reader stays unchanged.
Age4 is the unchanged reader. GroupOld opens the same block
as Group but uses its actual positions.

[F441](../00441-recsa-locate/README.md)'s learned locator
compares masked contexts around eligible capitalized words
to the last 32 visible IDs. Both edits produce the same search
input. We replay its archived full Scan and three searches
from [F444](../00444-recsa-index/README.md). Group sorts by
content, Time by chronology and Shuffle by a fixed permutation.
Each opens one aligned eight-ID block from the past. The
reader has no signal telling it which placement was used,
where the earlier name occurs or which answer to give.

**Gap** puts 15,360 unrelated wordpieces between mentions.
**Lead** places the same filler before both. A strict win
requires preferring the corresponding name under both edits
of one story. First counts correct full-vocabulary choices
on individual prompts, Both on complete stories. Changes
and 95% bounds use 5,000 paired bootstrap draws over the
128 stories, seed 5121.

## Interrupted stories

Hits count correct aligned block addresses. All recovered
pairs came from those hits. The new Group result gained
19 [12, 27] pairs against both Age4 and GroupOld, clearing
the required ten and positive lower bounds.

| Search | Hits /128 | Wins /128 | First /256 | Both /128 | Same wins as 256 | Gain over 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Age4 | — | 0 | 18 | 0 | — | — |
| GroupOld | 32 | 0 | 18 | 0 | — | — |
| Group | 32 | 19 | 35 | 7 | 8/8 | 11 [5, 17] |
| Time | 20 | 11 | 27 | 2 | 3/3 | 8 [3, 13] |
| Shuffle | 30 | 19 | 34 | 7 | 10/10 | 9 [4, 15] |
| Scan | 42 | 27 | 41 | 10 | 10/10 | 17 [10, 25] |

Group's advantage over Time was eight [0, 16] and over Shuffle
zero [−9, 8]. Neither lower bound cleared zero. In a descriptive
check of the win identities, Group and Shuffle solved only ten
of the same stories. Each solved nine the other missed. Group
kept 17 of Scan's 27 wins and gained two others. The net
difference from Scan was −8 [−15, −2].

At every correct Gap address all four learned searches gave
exactly the same name scores and first choices as supplying
the correct block to F511 at 128. We used that reference only
after scoring. It solved 90 of these 128 pairs with the right
address supplied on every question. The tree found the block
on just 19 of those 90 solvable cases. Of its 32 hits the
other 13 still failed with that block supplied.

## Intact stories

The target stays local, but an unrelated retrieved group now
appears closer too. Group lost seven of the original 83 wins
and gained three, giving a net change of −4 [−10, 2].
The safety criterion used the observed overlap with Age4.
We applied the 90% requirement to the point estimate.

| Search | Wins /128 | Same /83 | First /256 | Both /128 | Same wins as 256 | Change over 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Age4 | 83 | 83 | 114 | 41 | — | — |
| GroupOld | 83 | 83 | 113 | 40 | — | — |
| Group | 79 | 76 | 114 | 38 | 78/83 | −4 [−9, 0] |
| Time | 76 | 75 | 115 | 38 | 76/83 | −7 [−12, −2.975] |
| Shuffle | 77 | 76 | 112 | 39 | 76/81 | −4 [−9, 0] |
| Scan | 80 | 77 | 114 | 39 | 79/84 | −4 [−9, 0] |

## What remains open

The reader still needs a specified question time, a detector
for single-token capitalized words and an external locator.
The corpus uses artificial interruptions. [F516](../00516-recsa-transferage/README.md)
asks whether the age and safety results transfer to 384 other
open stories. A further test could check whether a second
proposal from a shuffled tree helps the reader. Count both
searches and compare their combined cost with one larger beam.

## Cost, scope and verification

Search cost matches F512. On Gap the three trees scored
15,384, 15,393 and 15,408 candidate vectors for Group, Time
and Shuffle across the 128 searches. Scan scored 81,706. The
same comparisons on Lead cost 15,409, 15,385, 15,419 and
81,858. These counts omit building the index, making
representations and running the reader. Each intervention
adds seven active entries at the question in each head of
each layer, removing one summary of prior weight eight
and returning eight keys with unit weight. We measured
quality without timing or training.

Use [Makefile](Makefile) on GPU 1 with a fresh OUT, the F146
cache and the listed archives. Run `make test preflight`,
inspect the controls and admit before `make run verify`.
On the same 4090 the BF16 reader reproduced every F512
unchanged, original-position and Group age 256 control on
both placements. We checked all addresses and slot changes,
hidden suffix edits, eligibility at the local boundary and
the thresholds. Time fell back on one intact pair, Shuffle
on three. Every other proposal was eligible.

A fresh process reproduced every array exactly, including the
new interventions and the control forecasts. The independent
CPU audit checked archive identities, placements, fallback,
scores, conditional hits and paired decisions. Both development
suites passed.
