# F560 · Can nearby votes from previous questions select one better memory?

The [F558](../00558-recsa-protected/README.md) reader reopens
one 128-subword neighborhood every 32 predictions. That neighborhood
touched the real earlier text about seven times in ten. Each
lookup discarded the seven other nominees. Can past hits support
the next lookup at a different point in the same story?

## Change only the selection of an address

Freeze the F558 open panel, evidence, four query times, eight
ordered addresses per question, neighborhood placement, budget,
local alternative and reader. Reuse every 2,048-story triplet.
Every proposal still comes from the same 126-score content
search. No source boundaries or upcoming text in the selector.

* **First** keeps the strongest address as before.
* **Cluster** gives each candidate one vote from each of the
  current eight hits within 96 subwords, including itself, then
  breaks ties by rank. This rewards nearby positions.
* **Trail** adds hits from earlier queries on the same history
  to the pool of both candidates and voters. Each step back
  halves a vote. Resolve ties in favor of more recent proposals,
  then earlier rank. The pool holds at most four lists. Start
  with no earlier lists. No lookahead or realized loss is used.
* **Wrong** rotates only earlier lists by 1,024 histories in
  the same placement. Use the current list unmodified. Charge
  the same pooling work as Trail.
* **Carry** limits the history to the first-ranked proposal of
  each of the past three queries, retaining all eight current
  candidates. Use the same weighted vote as Trail. This measures
  the cost of discarding lower-ranked hits.

The deployed reader sees one 128-ID neighborhood followed by
32 visible IDs, as in F558. Compare the complete protected
policy. All methods issue the same number of forecasts, lookups
and rereads. Count address comparisons separately from vector
scores. Use a ring of four lists, so the added work is bounded
independently of total history length. A repeated address counts
once per query. Overlap of the actual read with the retained
prefix is an evaluation label only.

## Check and decide

Bind F558 scores, prompts, weights and hashes. Reproduce First on
32 reporting rows in each placement as an identity check. Reissue
the disjoint pilot capability check. Validate pooling against a
scalar rule, synthetic ties and delayed clues, scrambled history
and future perturbations. Match complete replay in a fresh process.
Use a CPU audit of selected addresses, work, prompts, prices, mixture
bounds, estimates and decision. Retain the closed exam untouched.

Primary requires Trail over First by .005 bits per interrupted
subword, Trail over Cluster and Wrong by .002 each, and a gain over
First that is .005 larger after interruption than after removal.
Each requires a positive lower 95% endpoint. Require the original
.005 intact and removed protection against Local512 including upper
endpoints. Secondary assesses Cluster against First with .005 in
interrupted saving and .005 in additional saving relative to Removed,
with the same safety requirements. Report 5,000 paired whole-triplet
bootstrap draws, seed 5601. Point misses are negative. Interval-only
misses are inconclusive. Report changes in prefix overlap and Carry
as diagnostics. A method that identifies the right episode more
often can still select a worse reading position. This remains a
reused development set with teacher-forced endings and artificial gaps.
