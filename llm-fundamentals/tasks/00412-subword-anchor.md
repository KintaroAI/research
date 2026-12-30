# F424 · Which part of the message benefits from the reader's own table?

In [F418](../00418-subword-bridge/README.md) the mean of the
reader's embeddings for 15 subwords plus a final literal saved
.4055 bits against the strongest learned tree. Keep that tree
([Split](../00354-subword-relative/README.md)) and F258 frozen.
Use F418's exact inputs, same two 256-wide FP16 slots, adapter,
seed 4181, 4,096 updates and final evaluation, including its
eight immediate targets and delayed eight. Reproduce all Pool
scores before fitting.

## Cross two tables

Keep one literal ID as an anchor. Unless noted, the first slot
is the mean embedding of the first 15 IDs. The second is the
embedding of the final ID. Use the F258 reader table R or
the Split writer table W in each position. Scale each slot by
a fixed factor to match F418 Pool's RMS in that position before
rounding, estimated over the first 4,096 training rows only.
Adapt the two inputs jointly as in F418.

* Reuse RR (Pool). Train WR, RW and WW, changing one or both
  embedding tables.
* Permute reorders 256 coordinates by PCG64 seed 4241, using
  the same permutation in both RR positions. This changes
  coordinates but preserves distances.
* First averages the last 15 embeddings with the first word
  separate. Use R throughout. Keep the original pairs of donors
  with matched final two IDs for all arms.

## Retain an anchor alongside a learned summary

Use overlapping leaves at positions 1–8 and 8–15 for the first
slot. Keep R for the final literal.

* Overlap uses W for the mean of the overlapping leaves, with
  ID eight duplicated, otherwise as in WR.
* Tree uses Split to encode and merge the same overlapping leaves,
  then averages both resulting vectors into one. CopyTree repeats
  the procedure with [F327 Copy](../00327-subword-sibling/README.md).
  Require 99% whole-message reconstruction before averaging.
  No decoder outputs reach the listener.
* PoolDirect and TreeDirect use Pool and Tree inputs. Average
  both learned adapter outputs, normalize to F418's output length
  and feed that vector as the first position. Give the recipient
  its original embedding of the last ID in position two, with
  neither adaptation nor FP16 conversion on this literal path.
  This reduces learned output capacity and protects a recent ID.

Ten new fits. No new listener training. With known tables the
wire can carry one 512-byte vector and a literal ID, 514 bytes
versus 28 bytes for 16 packed IDs. Reader positions match. No
claim about storage savings or speed.

## Decision

Tree is primary. Require at least .02 bits saved per immediate
ID over Split, Last and an exchanged Tree message with the same
final two IDs. Require positive savings over Last in passages
without a shared ID and over that exchange for targets absent
in both sources. All paired lower bounds must be positive.
To rival Pool allow a penalty at most .02 bits with upper
bound below .02. F418 motivates these margins. Apply separately
to TreeDirect. A point miss is negative, bound-only miss
inconclusive. Other contrasts are exploratory. Report whether
Permute stays within ±.02 of Pool with both bounds.

Use F418's 5,000 paired draws by story or matched ending group.
Keep all 8,192 open F348 stories. Intervals hold initialization
fixed. Comparing to the writer's table leaves the independent
language-model question open.

## Gate and replay

Verify the archived code, weights, inputs, masks and schedules.
Reproduce Pool's three routes. Check overlapping leaf recovery,
scaling on training data, literal identity, donor assignment,
permutation and source dependence. Ensure future edits cannot
change first logits. Test one disposable update per arm, both
output gradients and frozen state. Requalify code, data or
model changes. Stop on failed admission, nonfinite loss checked
every 512 updates or campaign expiry. Reproduce all outputs
from saved checkpoints and audit schedules, scores, sample
logits, resamples and decisions on CPU. No closed exam.
