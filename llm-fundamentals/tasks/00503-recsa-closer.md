# F515 · Keep learned addresses and reduce apparent age to 128

[F511](../00511-recsa-fixedage/README.md) found a larger gain
from virtual age 128 than 256 on these 128 Gap stories when
supplied the correct location. This motivates an exploratory
check of the same change with learned addresses. No new data,
claims of independent confirmation, training or closed exam.

## Fixed design

Use [F512](../00512-recsa-relocate/README.md)'s 16K Age4
reader, BF16, both placements of all 128 stories, both edits.
Keep all learned proposals, eligibility, search inputs and
work fixed. Only change the eight virtual slots to start at
question minus 128. Re-evaluate Group, Time, Shuffle and Scan.
Reproduce unchanged Age4 and unshifted GroupOld from F512
on both placements and repeat Group at 256 for comparison.
Reuse the other 256 rows from verified F512. Keep fallback
decisions unchanged. The intervention has no access to the
correct address, answer or true placement.

## Decisions

Repeat F512's primary and secondary tests with exactly
the same requirements. The primary at 128 needs at least
ten net interrupted wins over each of unchanged and GroupOld,
with positive lower bounds, plus at least 90% of the same
intact Age4 wins. The grouping test needs positive Gap
differences and lower bounds against Time and Shuffle.
Separately require Group at 128 to beat Group at 256 by
at least one net Gap win with positive lower bound and the
same intact safety. Point misses are negative and intervals
alone inconclusive. Resample 5,000 whole stories using the
same F512 draws. Report overlapping answers, correct first
choices, and absolute and paired differences by placement.

## Controls

Verify F512 and all dependencies before scoring. Rebuild
every F441 and F444 candidate input and all chosen slots.
Require exact reproduction of the Age4, GroupOld and
Group256 answers in both placements. Check age 128 under
future perturbations and at the local boundary. On Gap,
check answers against the F511 oracle only after learning-free
inference, when the learned location matches that oracle.
Keep that diagnostic outside placement selection and report
any cross-device differences. Fresh replay and independent
CPU audit of ages, original groups, answers and decisions.
Stop on a failed prerequisite, contamination or nonfinite
result.
