# F403 · Will practicing the latest format also protect the first?

[F396](../00396-subword-stableforecast/README.md) uses the original
writer to help a changing reader remember an earlier format.
Does this protection propagate when the snapshot is replaced?
Proceed only if Practice passes F396 and matches the saved data.

## A second update

Call F354 Split generation zero and F396 Practice generation one.
Start from the complete generation one state, including the slow
teacher, with a fresh optimizer. Continue F396 Practice unaltered
except for the training windows and choice of snapshot. Both arms
use the same 196,608 windows of 128 training subwords, using the
F373 boundary rejection rule, seeds 4031 for unique start positions
and 4032 for replacements. Exclude every F373 training start.
This does not exclude overlapping windows or shared stories.

* **Latest** uses the generation one tree to encode each altered
  64-subword input as an additional exercise for the live decoder.
* **First** uses the original generation zero tree instead.

Keep the frozen snapshot fixed throughout each 12,288-update run.
Use F396's cosine schedule, equal short and long prediction weights
and 0.25 additional loss on the snapshot's root. No old text log,
version hint, saved message supervision or new tuning. Stop an arm
if validation token accuracy is below 90% at both 2,048 and 4,096
updates. Count early stops as negative.

## Score the same records across generations

Replay both immutable archives of 2,048 messages from F396. Also
write fresh messages from the final model. Read all three using the
same updated tree. Count intact messages, subword accuracy, losses and
repairs. For each old archive, compare to its read at generation one.
For fresh writes compare to the generation one fresh read. Score
touching and gapped 16- and 32-subword ordering on F373 as in F396.
Report Latest minus First, including the oldest archive.

Require 85% complete messages for every generation, 45% exact
ordering on four touching 16-subword pieces and 40% for 32.
Require both historical archive rates and both touching order rates
to stay within five percentage points of generation one, with paired
95% lower bounds above −5 points. Use the F359 paired 5,000-draw
interval for order. For copying resample 2,048 records 5,000 times
with NumPy seed 4033. A point miss is negative, a bound miss alone
inconclusive. Primary decision is Latest. Report First separately.
This tests smooth continuation on related stories and fixed panels.
It does not test a switch to a different domain or indefinite retention.

## Qualification

Require both past byte arrays, reads and all four order scores to
match F396. Check that substituting unrelated messages breaks exact
recovery for over 99% of the test sample. Verify the scheduled
inputs, timing of snapshots, losses, encoder and decoder updates
and frozen source state. Repeat the evaluations in a fresh process,
then recount every outcome independently on CPU. GPU 0. Stop on
failed prerequisites or replay. Allow 65 minutes for the campaign.
