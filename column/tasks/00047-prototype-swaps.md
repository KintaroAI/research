# 00047 · What changed when a correct prediction was lost?

**27 December 2026** · [C56](../00056-prototype-swaps/README.md) · [C55](../00055-random-exploration/README.md)

Warmup missed 607 previously correct examples of left pattern 1
on seed 42. In 161 losses the winning IDs were identical at both
endpoints. Did changed label votes suffice to break most of the
lost decisions, or would changed winners have done the same?

## Frozen diagnostic

Use the pinned C55 evidence, summary and coverage for both seeds,
all four policies and the identical 4,096 held-out scenes per seed.
Keep the two groups, four cells per group and eight prototypes per
cell. At 16 and 64 take prototype locations P and label counts V.
Cross them within matching cells and indices, keeping the same
normalization, nearest-winner ties, probability averages and joint
product. There is no fitting or feedback. Run on CPU, one thread.

Use the two intact endpoints as controls. Check joint and local
Brier and accuracy, and correct counts on every pattern. Record
losses and recoveries relative to 16 for each combination. For
each example correct at 16 and wrong at 64, split into four bins
according to which isolated change can flip it from right to wrong.

- Votes alone, when P16 V64 fails and P64 V16 succeeds.
- Locations alone, for the opposite outcome.
- Either, when both fail.
- Together, when neither fails.

Count losses with unchanged winner IDs as a consistency check.
Also record how many of the gains at 64 survive reverting either
part. Score joint forecasts separately. Count predictions exactly
tied for top probability to guard against an argmax artifact.

## Decision

The primary question is which isolated change breaks more of the
607 lost cases. Require a strict majority of all losses and more
than the other change to prioritize that mechanism for a live
intervention. Count 'either' for both. If neither qualifies, treat
the results as inconclusive. Check the direction on losses pooled
over the other patterns, policies and seeds, showing seeds separately.
Do not infer independence from pooling repeated scenes.

Report both whole-network scores and correct cases gained or lost
by undoing a change. The C55 example was selected retrospectively.
A swap breaks the coupling between cell identities and their history.
A repair in a frozen model gives a candidate for an intervention
and cannot show that the same change helps during learning.

Stop on any archive mismatch, intact score discrepancy beyond 1e-12,
inconsistent partition or failed independent reconstruction. Keep
the closed exam sealed. No further arms or changes to these criteria.
