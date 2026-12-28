# 00059 · Can a short list reopen useful XOR inputs?

**28 December 2026** · [C68](../00068-reopen-links/README.md) · [C66](../00066-single-partner/README.md)

On independent fair inputs C66's Adjusted found both originals on
10/32 lists. Every one solved XOR within 20 updates of wiring. The
other lists made all 2,788 final errors. Open kept all 276 pairs and
made 528 errors at equal calls. Should four places be permanent?
More observations should improve the weak conditional association.
Reopening also discards trained pairs and may buy access too late.

## Same exposure and selection costs

Replay the four C66 Independent and Hidden histories on 6501, 6502,
6601 and 6602. Add 6801 and 6802 as a separate fresh block. All 24
senders draw independently at rate 1/2 from scene one. Eight receivers
target the XOR of adjacent originals on a hidden ring. In Hidden,
targets come from an independent inaccessible ring. Use the same clean
reports, layouts, 640 scenes and fresh 256-scene fair test per seed.
Confirm Permanent and Open against C66's archived traces and scores.

Each receiver predicts with its leading pair, then reconstructs the
answer from its guess and correctness bit. A tie or unseen entry
predicts zero. Update the leader and the nonleader with fewest checks
as in [C64](../00064-waiting-pairs/README.md)'s Count. No labels,
roles or test answers enter the choices. Two pair checks on every scene.

All methods start with 276 pairs. For scenes 1–512 also update
sender counts against reports in high and low activity groups defined
by majority among the other 23 senders. Rank after feedback at 128,
256, 384 and 512. At each date sort 24 scores per receiver and keep
the four highest, breaking ties by lower sender ID. Adjusted sums
group size times absolute covariance. All restricted methods start
with the same Adjusted list at 128.

- **Cumulative** ranks by Adjusted from all observations so far.
- **Permanent** computes the same new rankings but ignores them.
- **Window** uses Adjusted on only the latest 128 scenes.
- **Raw** reopens using pooled covariance from all observations at
  the last three dates. This matches the starting list.
- **Open** computes the same rankings as Cumulative. Ignore them
  throughout and keep all 276 pairs.

At each revision drop every pair with an excluded sender before
creating new pairs. Preserve survivors' histories and priority. Every
entrant starts empty, including returning pairs. Keep no dormant
pair state. Recompute the leader immediately, with lower pair ID
breaking ties. New judgments can affect only subsequent answers.
Stop counting after 512, leaving 128 scenes of final practice.
Charge for sender counts, ranking, checks, pair slots at peak and
after wiring, and CPU time. Distinguish the extra sorting budget
from unpadded C66.

## Measurements and decision

The main metric is final frozen errors per 2,048 predictions per seed.
Also freeze immediately before and after each revision on the same
fair test. Measure live errors in each 128-scene interval, late
(385–640) and lifetime. Compare late errors on common strict votes,
count corrections and new errors on matched live and test examples,
and track hypothetical majority substitutions. Always use actual
predictions. Report Hidden separately.

Distinguish retaining the pair, using the pair with an exact 0110
table and predicting correctly. At each revision count gains and
losses in access and exact leaders. For newly accessible pairs
measure time to first check, first exact leader and lasting exact
leader through the next 128 updates before another revision. Count
failures too. Check whether initial omissions and later evictions
account for remaining errors.

1. Prefer Cumulative under the six-pair constraint if it beats Permanent,
   Window and Raw separately on **all four** aggregate counts (late,
   common strict late, lifetime and final) in **both** earlier and
   fresh blocks, with no seed worse than Permanent on late or final
   errors. Require six or more exact leaders at 640 on every seed,
   matching C66's six-list goal with an added competence requirement.
   Report any partial wins if these conditions fail.
2. Replace Open generally only if that gate passes and Cumulative has
   no more late, lifetime or final errors than Open in either block.
   Otherwise keep the memory tradeoff explicit. If the same four
   error wins over the restricted controls recur in both Hidden
   blocks, leave the interpretation unresolved.

Stop for archive drift, disagreement in the independent recount or
unmatched pair checks. Repeat from scratch and compare evidence,
summary and offline viewer exactly. CPU and open probes only.
No extra seeds, tuning, or further run conditions.
