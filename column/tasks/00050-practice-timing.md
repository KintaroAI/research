# 00050 · Does an early lead survive a switch to random practice?

**28 December 2026** · [C59](../00059-practice-timing/README.md) · [C58](../00058-live-practice/README.md)

On C58's two streams Periodic had 495 and 104 more correct pairs
than Random at 64, then 30 and 44 fewer at 4,096. Did continued
selection cost that lead, or would Random catch up anyway?

## One change to timing

Reproduce C58 Random and Periodic with **original votes only**.
Keep the two C58 streams and initial cells (seeds 44 and 45),
one CPU thread per run, 4,096 fresh batches of eight noisy scenes,
and the same subsequent 4,096 held-out scenes. Freeze and score
at 0, 16, 64, 256, 1,024 and 4,096. Save an extra unscored
snapshot at 4,032 to check the late switch.

| Policy | Steps with guidance |
|---|---|
| Random | None |
| Periodic | Every step except multiples of four |
| Early | Periodic through step 64 only |
| Late | Periodic on steps 4,033 through 4,096 only |

On guided steps choose the highest mean disagreement across the
two groups, taking the first tie. Otherwise take the first scene.
Compute both groups' scores on all eight scenes before either
receives its own label. Both use the same choice. No unselected
labels or test examples may guide practice. Count requests, labels,
cell updates and actual changes in choice. Early and Late each
allow 48 guided steps. They can change different numbers of inputs.

## Decisions fixed before the run

- **Match Random.** Require Early to reproduce Periodic's strict
  lead in correct pairs at 64 and at 4,096 have at least as many
  correct pairs as Random with joint Brier no higher, on **each**
  seed. Use zero margins as in C58's accuracy check. These are
  paired deterministic decisions. Even small costs matter before
  replacing the simpler rule. Require actual differences in chosen
  scenes from Random on both seeds. If both seeds miss on a common
  metric, report a cost. Other failures are inconclusive.
- **Duration.** Require a strict lead in correct pairs over Random
  at 64 and every subsequent scored checkpoint on both seeds to
  call the lead sustained. For the scenes only Early got right at
  64, partition later outcomes into both right, Early alone,
  Random alone and neither. Count those Early got right at every
  measured checkpoint from 64. Also track the converse set.
  This separates losses by one learner from catch-up by the other.
- **Timing control.** Compare Early with Late and Periodic at 4,096.
  Prefer the earlier window over the later window only with strictly
  lower mean joint Brier and no reduction in
  correct pairs on both seeds. Report both signs and magnitudes
  even for mixed results. Track gains and losses since each preceding
  snapshot, worst local accuracy and exposure for each policy.

Stop on any mismatch of C58 control decisions or frozen scores,
wrong budgets, leakage, unequal prefixes or failed independent
reconstruction. Otherwise finish both seeds. No retuning, extra
arms or closed exam. This revisits C58's stationary streams and
cannot establish replication on new seeds or retention across tasks.
