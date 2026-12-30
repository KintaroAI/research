# F404 · Keep recent text while looking for an older name

**Negative on recovery of the same older names.** [Plan](../tasks/00392-subword-protected.md)
· [Gates](../tasks/00392-subword-protected.json)
· [Inference](../dev/subword_protectrecent.py)
· [Decisions](../dev/protectrecent_probe.py)
· [Tests](../dev/test_subword_protectrecent.py)
· [CPU audit](../dev/audit404.py) · Sources `c5e82e45`, `ff580dc7`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00404/001_protected/verified.json)

**Tree kept all 116 recent wins and added 28 older ones. Only eight
of those 28 were among F400's 46 older wins.** The new walk brought
just 10 of those 46 cues into view. Even a perfect reader could not
have met the target of 23 on these routes. The literal index kept
all 116, added 29 and recovered 10 of the earlier 46.

## A correction to the starting count

The first setup check stopped before scoring. [F400](../00400-subword-backtrack/README.md)
won 53 pairs, seven nearby. Six of the seven were also Recent wins.
Pair 63 was a new near win. Relative to Recent that makes 110 lost
near wins and 47 gains including 46 older ones. The plan's opening
sentence counted 109 losses by treating all seven as shared. The
[recount](/home/user/data/research/llm-fundamentals/exp_00404/prior-overlap.log)
and corrected setup restrict the recovery test to the 46 older wins
as planned. The 111/116 retention threshold, 23/46 recovery threshold
and five percentage point net criterion stayed unchanged.

## What changed

Each of [F325](../00325-subword-suffix/README.md)'s 384 pairs changes
one earlier first name. A win requires strictly preferring each
version's own name to the other at its next mention. There are 128
pairs in each band. Keep the latest 160 subwords in every prediction.
Search the earlier two 64-subword records of each story among 24,576
records in total. Replace F400's third record with an unrelated
filler at the same address. The query is the **first 96 of the latest
160**. The other 64 are used only for the final prediction.

Run [F386](../00386-subword-confirm/README.md)'s width-64 tree or
literal Rare index. Price two candidates on observed text with
the frozen F258 reader. Neither the name choices nor story boundaries
enter selection. Freeze the route and decision across both edits
using one random spelling per story. A near edit then changes only
the protected text. An older edit changes only retrieved text and
only if the route reached that record. No near win counts as
successful retrieval.

**Anchor** prepends the winner. **Walk** adds its immediate
chronological predecessor before that winner. **Unrelated** uses
a random filler instead of the predecessor. Force always reads
the longer view. Hard uses it on acceptance and falls back to
Recent on refusal. Soft gives the long view 75% weight on
acceptance or 6.25% otherwise, the rest to Recent. This is one
next-token prediction with no opportunity to update those weights.

## Results

| Search and read | Older cue read / 256 | Force | Hard | Soft | Soft near / middle / far | Soft live |
|---|---:|---:|---:|---:|---|---:|
| Recent | 0 | 116 | 116 | 116 | 116 / 0 / 0 | 116 |
| Tree Anchor | 11 | 126 | 125 | 125 | 116 / 8 / 1 | 123 |
| Tree Walk | 48 | 150 | 145 | 144 | 116 / 8 / 20 | 141 |
| Tree Unrelated | 11 | 125 | 125 | 125 | 116 / 8 / 1 | 123 |
| Rare Anchor | 20 | 128 | 124 | 124 | 116 / 6 / 2 | 124 |
| Rare Walk | 59 | 152 | 145 | 145 | 116 / 7 / 22 | 145 |
| Rare Unrelated | 20 | 127 | 124 | 126 | 116 / 7 / 3 | 126 |

| Paired Soft difference, percentage points | Tree | Rare |
|---|---:|---:|
| Walk minus Recent, all 384 | +7.29 [4.95, 9.90] | +7.55 [4.95, 10.16] |
| Walk minus Anchor, 256 older | +7.42 [4.69, 10.55] | +8.20 [5.08, 11.72] |
| Walk minus Unrelated, 256 older | +7.42 [4.69, 10.55] | +7.42 [4.30, 10.55] |

Tree Walk minus Rare Walk was −0.26 points [−2.86, 2.60].
Intervals use 5,000 paired story resamples within distance bands.
Both walks passed the net and retention checks. Neither recovered
half of F400's older wins. Tree regained 3/24 middle and 5/22 far,
Rare 4/24 and 6/22. All 19 additional Tree wins over either control
came from the far band. Forcing Tree Walk gave six more wins overall
than Soft, retaining 115/116 recent wins. Its 116 near wins include
one new pair. Forced Rare Walk retained 113/116.

Tree priced the actual older cue among two candidates 14 times,
Rare 21. Tree chose the true story's newest eligible record 51
times and oldest eight times, Rare 59 and 16. No padding was needed.
Of 384 selections Tree accepted 49 and Rare 65. Accepted queries
accounted for 27/28 and 26/29 of the older Soft Walk wins. Rebuilding
with all edits reversed changed 194 Tree and 29 Rare winners, 86
and 27 on near edits where the query itself changed. The live column
uses each spelling's own route. Those wins can reflect changes to
other stories or the partition, so the fixed tests carry the claim.

## Cost and scope

Recent alone costs 160 reader positions. Candidate pricing adds 920
positions per query including its reference. After pricing, Anchor
uses 224 positions for Force or 384 for Soft. Walk and Unrelated use
288 for Force or 448 for Soft. Hard Walk averaged 1,096.3 positions
including pricing on Tree and 1,101.7 on Rare. These logical counts
exclude index construction and lookup. The shared GPU 1 run took
19.0 seconds, with 19.3 seconds for verification and audit. No
training or ordinary-text evaluation was performed.

This is a known edited panel. The new policy moves the query,
changes the index and protects more recent text together. To
isolate the value of the fallback, keep F400's original long
predictions and substitute Recent for its short 96-subword view.

## Reproduce

Use the verified open F257, F258, F325, F370, F376, F386, F392 and
F400 inputs. Set `OUT` to a fresh directory and run `make test
preflight`, then `make run verify` after admission. The setup verified
24,194 distinct source and filler documents, all four F325 baselines,
32 F386 decisions, F400 outcomes, both banks and all protected
boundaries. Supplying the true latest eligible address recovered
the exact Full histories and 296 original wins. Replay reproduced
all arrays and scores and a separate CPU recount confirmed the
routes, mixtures, wins, logical budgets, intervals and decisions.
