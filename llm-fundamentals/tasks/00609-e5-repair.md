# F621 · Can we keep useful rankings without the drift?

**1 January 2027** · Test three independent changes to F619's C against
frozen A and C in one matched comparison. Budget up to two hours, one
seed 619, two new fits, GPU 0. No additional arm, model selection on
open results, reader training or closed exam. Keep F619 and F620 intact.

## Three alternatives

1. **H, hybrid** · Build the F618 mean tree A from original ordered leaves.
   Use its exact top level. Compute the two lower levels with frozen C
   directly from the original windows. Charge both builds. Verify the
   top choices, not just the number opened. No new fitting.
2. **L, distribution alignment** · Train a fresh C with its original
   objective plus a moment loss. For each of its first two levels
   match the mean vector and coordinate standard deviations of its
   outputs to the frozen raw archive. Sum squared differences over
   coordinates for each statistic, add them and average over depths.
   Population variance, epsilon 1e-8, coefficient one. Keep ranking
   and moment losses separate in the logs.
3. **M, mixed depth** · Train a fresh C with equal weights on its
   original objective and one mixed ranking loss. In each 1,024-window
   archive randomly partition the 256 consecutive groups of four
   into 85 raw, 85 pair and 86 quartet groups per update. Open four
   leaves, two learned pairs or one learned quartet accordingly.
   No repeated or omitted candidate leaves. Match the same hard
   annotation and frozen maximum descendant distribution as F619.
   Use a separate deterministic partition RNG. Do not train the
   third merge. Check that hard labels point to the right mixed group.

B and D stay out. Use one vector of width 768 for all five methods.
Keep F619's C initialization, architecture, streams, F444 similarity
order seed 610, detached E5 leaves, fitting hyperparameters, AdamW,
4,096 steps, 128 queries per update and two trained merges exactly.
Select both new checkpoints at the F619 intervals on the original
two-level development objective only. Log auxiliary objectives.
This makes the selection rule comparable and can miss alternatives
with better calibration. No tuning after seeing the public data.

## Evidence

* Repeat the held-out F619 SQuAD retrieval and all four open F611 panels.
  Measure the top four distinct records, score all supporting sessions
  and any, include the impossible cases and charge the 30 unsupported
  requests. The primary metric is LongMemEval S all@4 on the same 470
  supported queries. Use the F619 comparisons ceiling, all original
  windows, 32 then 16 then 8 groups, at most 16 final windows. Compare
  both new and lost successes against A and C with paired intervals.
  Report work and cached time separately. The fixed-depth top scan is linear.
* Compare each learned level with A, direct 16-window survival at each
  depth, and full held-out search on 8,439 questions. Compare geometry on
  all 500 original LongMemEval histories as in F620. Check center shifts,
  score correlations, winner changes, spread, rank, and the frequency
  and margins of wins by the 64 unchanged singleton vectors at every level.
  Include the actual relevance of those singleton windows and incomplete
  histories separately. Preserving a relevant singleton matters too.
* Require exact A and C agreement on reference rankings and work,
  including ties, H top choices identical to A with C lower summaries,
  fixed NoLiMa rotated cues, independent CPU replay, and matched F620
  geometry controls. Charge the real full-history snapshot cost and
  report sorting separately when shared. Exclude diagnostic scans from
  query cost. Reusing open panels cannot establish out-of-sample gains.

## Decision and admission

Seek at least 390 complete LongMemEval successes, above A's 388 and C's
379, under 133,692 comparisons across 500 requests. For transfer require
a positive full-route change on held-out articles against A's 7,703.
Report separately whether a change beats C's 7,743. Prefer gains that
hold on multi-session questions. A calibration improvement needs fewer
irrelevant singleton wins and lower absolute top mean offset than C.
None of these alone justifies adoption. Report all adverse changes and
uncertainty. No seed sweep. Stop on failed controls or nonfinite loss.

Before fitting, check hashes, SQuAD controls and isolation, the F619
training stream and initialization, frozen inputs, finite gradients
at both layers and the mixed objective with planted labels and damaged
coverage. Reproduce F619 A and C on open samples including real
singletons. Verify H top and both lower layers, full opening and
partial-group ties. Require exact F619 controls and the two-part
hybrid on every evaluation case before drawing conclusions. Recheck
on configuration changes.
