# F518 · Matching permission to the question gave an uncertain five-win gain

**Inconclusive.** [Plan](../tasks/00506-recsa-stratify.md) · [Checks](../tasks/00506-recsa-stratify.json)
· [Assignment test](../dev/recsa_stratify.py) · [Fixtures](../dev/test_recsa_stratify.py)
· [CPU audit](../dev/audit518.py) · Source `d6516012` · Tag `exp/00518`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00518/001_stratify/verified.json)

**Choose scored 370 strict wins. Reassigning its decisions within
story groups gave an exact expectation of 364.974.** The gain of
5.026 barely cleared the five-win floor. In 951 of 10,000 random
assignments the score reached or exceeded 370. The one-sided
randomization p value was .0952, above the .05 threshold.

## Why revisit assignment?

[F517](../00517-recsa-permission/README.md) let the locator choose
between ordinary Age4 and showing an earlier group at virtual age
128. Its 13-win advantage over a half-panel rotation compared the
actual 370 with a single reassignment scoring 357. That rotation
always swapped [F228](../00228-fold-scatter/README.md) decisions
with [F242](../00242-path-transfer/README.md) decisions. It could
therefore reflect different frequencies of opening the earlier
group in different types of story.

Hold fixed the two frozen predictions for each of 384 open stories
under both placements. A strict win requires correctly favoring
each of two names after its respective edit. Move both permissions
for a story together, keeping assignments inside each original
stratum. This preserves the count of each combination of decisions.
One placement leaves the story intact and the other inserts 15,360
IDs between the mentions.

| Original stratum | Stories | Intact opens | Intact wins | Expected | Interrupted opens | Interrupted wins | Expected |
|---|---:|---:|---:|---:|---:|---:|---:|
| F228 medium | 96 | 34 | 90 | 90.292 | 94 | 29 | 28.396 |
| F228 far | 96 | 41 | 68 | 68.865 | 82 | 23 | 21.354 |
| F242 transfer | 192 | 95 | 129 | 127.557 | 161 | 31 | 28.510 |
| Total | 384 | 170 | 287 | 286.714 | 337 | 83 | 78.260 |

For each cell start with the wins from ordinary Age4. Add the
number of permissions granted times the mean change from showing
the extra group. Summing gives 70,075/192. The mean of 10,000
random assignments was 364.9815. We used seed 5181, allowed
fixed points and included the observed result once in the p value,
giving 952/10,001.

## What survives

F517's retention counts stand. This control weakens the evidence
that matching individual decisions to the question improves the
combined result. It assumes exchangeability within three broad
groups. The comparison tests only hard choices on reused open
stories with a known question time. It cannot establish safe
retrieval when the source is absent.

Run the [Makefile](Makefile) with F517's verified archive and a
fresh output directory. Run `make test preflight`, inspect and
admit, then `make run verify`. The CPU comparison reproduced every
hard and rotated score, checked the expectation by exhausting six
toy assignments and replayed all 10,000 permutations in a fresh
process. Independent CPU checks recomputed the exact expectation
over all recipient and donor combinations and verified every draw.
Both development suites passed. No new forecasts or training.
