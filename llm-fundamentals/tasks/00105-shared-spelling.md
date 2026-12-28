# F00117 · Can one changing Transformer read through two spellings?

**28 December 2026** · [Report](../00117-shared-spelling/README.md) · [F113](00101-protect-return.md) · [F115](00103-wake-parent.md)

In F113, a moving learner forgot the exchange after a return to
ordinary text. F115 is testing whether two learners can protect
each other. Its outcomes are pending. [F99](../00099-lock-map/README.md)
identified a smaller alternative to a second Transformer on short
streams. Test the smallest useful change first. Can reading the
same learner through a learned spelling map suffice while leaving
its updates exactly as in F113?

## What to reuse

Repeat the SG and GS Early and Late trajectories, seed 2701.
The two offsets differ by 32 passages on otherwise identical
stories. Start at F113’s Recent alarm and use its saved snapshot
as the reference for learning the map. Confirm the alarm using
the original stream of invited prefix winners, the stream and
probe hashes, and the saved and moving state hashes. Reuse the
prefix of each trajectory. Plain must remain silent and reuse
F115's Plain losses exactly. The closed exam stays sealed.

Learn from the next 160 passages. Use only F99's 27 by 27 map at
a single fixed rate of 0.01 on the frozen snapshot, no rate search.
Apply its original stability rule to readings at 128, 144 and 160,
including its identity rejection check on the last 64 observed
passages. The map learns in parallel with the ordinary moving
updates. No update to a body reads this auxiliary loss. No spelling
metadata, label or probe informs the decision. A rejected lock is
a failed case. Use the identity as its fallback. Record even a
stable but incorrect permutation as an identification failure.

For a locked map, relabel the full observed passage including
context and targets. Leave all 256 logits in the loss. Use exactly
the same model for either reading. Charge the temporary snapshot,
discovery state, forecasts and private parameters. Separate peak
from persistent storage. Disclose any extra working copy during
map training. Keep no temporary body in the primary path once
the permutation is stored.

## Compare the serving rules

Score the last 96 characters on the actual history. At the start
of each suffix use F115’s equal mixture over the best eligible
original and every offered reading. Until the alarm only moving
is offered alongside the original. Keep moving and the saved
snapshot available until 160 observations after the alarm. Then
replace them with the following two readings.

- **Shared** reads moving as given and under the learned map.
  Continue all moving updates on actual text. This is the primary
  comparison. Reproduce F113's weights, optimizer and raw losses.
- **Duplicate** reads moving twice unchanged. Match its weight
  in the mixture and charge two calls to isolate the map.
- **Frozen** uses two views of the saved snapshot and no further
  updates. This measures the value of continued practice.
- **Always** and **Winner** reuse F115 with the same original
  selector and adaptive weighting. Respect their own learning
  decisions from the alarm onward. Always offers the saved and
  moving copies. Winner allows either copy to update.

As a secondary cost test, extend F116's prefix agreement rule to
three forecasts. Require the prefix winner to lead each rival
by at least eight bits after the same suffix target, which is
still predicted with all forecasts. Drop both rivals only for
the remainder. Ties favor original then the unchanged view. Show
costs on frozen probes with reusable prefixes. No savings claim
for backpropagation or actual GPU runtime.

## Decision before results

Require all four altered cases to pass separately. Each changed
case must recover the true permutation without using any targets
beyond its discovery window. For Shared, require the following in
bits per character.

1. At the middle checkpoint gain at least 0.03 on Hio against
   opening. Keep H at middle and final within +0.03 of opening,
   and Hio final within +0.03 of its own middle loss. Keep every
   older test within +0.03 of the selected original at both.
2. Stay within +0.03 of Winner on H and Hio at both endpoints,
   over the exchange, on the first 64 return passages and across
   the return. Count the first 160 passages in live acquisition.
3. Credit the learned interface only if Shared beats Duplicate
   by at least 0.03 on H at middle and Hio at final. Attribute a
   benefit to continued practice only if it beats Frozen by 0.03
   on Hio at middle and H at final. For early commitment require
   every final and middle probe within +0.01 of full Shared and
   a 10% saving in total cached forecasts at both times.

With an exact involution, each view's input on H is the other's
input on Hio. Their equally weighted pair is invariant by
construction. The selected original may differ. Report the
individual readings, compare swapped probe arrays and avoid
interpreting this as two independently retained skills. The task
is one already familiar kind of spelling change on one source.

Stop on input overlap, differing histories, invalid clocks,
nonfinite costs or unreproduced predictions. Independently verify
losses, decisions, resource counts and permutations. Repeat from
reproduced F113 and F115 archives. No replay for model learning.
