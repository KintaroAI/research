# F295 · Can restoring the old text table rescue unreadable words?

[F292](../00292-subword-integrity/README.md) found that the Mean
reader lost 810 previously readable frequent IDs on inserted markers.
Its 763 corroborated losses in real stories motivate a frozen
counterfactual. Among lost rows, the mean ratio of current to old L2
norm was 1.53, versus 1.14 among intact rows. Mean directional cosine
was .62 versus .69. Both changes deserve controls.

## Intervention

Freeze the F263 reader, all merge and descent weights, all hidden
blocks, all queries and every row outside the 10,000 text IDs. Compare
**all rows at once**, without selecting words from errors or test labels.
Use each arm's own F259 text table. The unchanged condition uses F263
for both input lookup and output logits. For each alternative table,
use it on input alone, output alone, or both. This gives ten conditions.

* Old uses the exact F259 rows.
* Norm preserves F263 directions and restores F259 lengths.
* Direction preserves F263 lengths and restores F259 directions.

Compute lengths and substitutions in float64 and round rows once to
float32. Restore both sides with the complete old table for the primary
test in Mean. Treat Vector, the separated interfaces, length and
direction interventions as diagnostics. Report each condition regardless
of the primary verdict. The two tables are tied in training. Untying at
inference isolates the two routes. A rescue implicates the changed
interface at fixed downstream weights. A failed swap could reflect
co-adaptation and cannot establish destruction of the signal inside
the reader.

## Open panels and readout

Use F257 report IDs with the final incomplete 256-ID block removed.
Re-encode the exact enclosing 64-ID block once per input table. Read
the serialized eight-ID leaf and, separately, the true serialized
64-ID root followed by free descent. Output-only swaps must receive
identical packet bytes. Use FP16 on every edge and BF16 Flash attention
on the 3090. Score the original ID by top choice out of 10,000. Save
the rank by strictly higher logits, including ties in diagnostics, to
distinguish partial improvement from actual retrieval.

1. Reuse all 7,808 F292 first occurrences. The primary group has 5,239
   IDs with at least 1,000 training occurrences excluding all 16 F288
   actor names. Track the 870 Mean leaf regressions, meaning correct
   under F259 and wrong under F263. Also show the 763 corroborated by
   inserted markers. These groups enter scoring only. Separately show
   all 19 space-prefixed and three plain Kate occurrences.
2. For a change of context, discard **every** 256-ID block touched by
   those requests, including Kate, and every block containing an F263
   report row. In the 3,910 remaining blocks take the first occurrence
   per ID. This adds 6,187 markers, including 5,014 primary IDs. These
   are new positions in the same open split. They may repeat stories
   and words. No natural markers in either set have zero F257 training
   occurrences. Include all low-frequency misreads.
3. Repeat the original F263 report with 2,048 spans starting at offsets
   0, 768, ..., 2,047 × 768. Measure all 131,072 positions, exact
   eight-ID leaves and exact 64-ID passages. This token-weighted check
   overlaps the first panel. It protects ordinary reading performance.

Count correct, repaired and damaged cases versus unchanged, with
frequency groups 0, 1–99, 100–999, 1,000–9,999 and 10,000+, using
training counts only. Give examples of both rescues and new errors.
The F292 inserted panel is not rerun.

## Primary verdict and safety checks

A **useful repair** requires the full paired old-table swap in Mean to
meet every criterion below, against unchanged F263 on this card.

* Restore at least one quarter of the 870 primary leaf regressions,
  gain at least three percentage points net on all primary first
  markers and lose at most 1% of originally correct primary markers.
* Gain at least three points net on the disjoint primary leaf markers
  while losing at most 1% of originally correct ones.
* Preserve token accuracy on the F263 report to within 0.5 percentage
  points from both leaf and root, and exact 64-ID passage recovery from
  the root to within two points. Improvements always qualify.

Use integer counts. A negative result can include a useful localized
effect and substantial collateral damage. This screen concerns a
single checkpoint pair per arm and fixed open text. Do not pick a
different winner as the primary outcome.

Require F292 unchanged marker decisions to match exactly on both
paths, and at least 99% agreement with the F263 cross-card report
at each depth. Verify input and output isolation, exact rollback,
unchanged non-text weights, altered input packets and source erasure.
Test a cyclic output-row permutation, known ranks, changed markers,
empty bands and verdict boundaries. Independently rebuild panels
and all four tables from upstream artifacts on CPU. Save decisions,
rank diagnostics, table and packet hashes and example bytes. Replay
from fresh checkpoint loads. Stop on failed setup, nonfinite values,
replay mismatch or commands longer than 15 minutes. No training.
Keep the closed exam sealed.
