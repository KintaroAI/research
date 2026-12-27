# 00015 · Can a few local comparisons discover the right branch?

**Date** 2026-12-27

[Column 23](../00023-find-the-cue/README.md) compared every cue and pair and
then used two reserved blocks to select and validate its answer. Test whether
continuous competition can solve the same puzzle while activating at most
eight of the 225 possible cue and spatial pair combinations per scene. Does
spending half the budget on a challenger help overcome an early shortcut?

## One continuous stream

Use the exact [Column 23 generator](../dev/find_cue.py) with seeds 0 and 1.
On each of 1,792 scenes six markers arrive once each, separated by zero to
four blanks. The learner sees six fair bits. A before B means AND of bits 1
and 2. B before A means NAND of bits 3 and 4. Repeat with bit 2 in the target
replaced by an independent, invisible bit H. E/F agrees with A/B with
probability 7/8 for the first 1,280 scenes. The final 512 use uniform orders.

Give the learner one correctness bit after its single deployed prediction.
For a binary answer this identifies the outcome. Allow that outcome to reach
only the active banks. Count this internal fan-out separately. There are no
validation labels, stage indicators, freezes, retries or stored examples.
The clock is used only to rotate challengers and record measurements.

## Local rule and competition

Use the 15 marker pairs and two directional banks per cue from Column 23.
Each bank has 15 receivers, one per candidate pair of bits. A queried pair
sends a two-bit patch symbol. A receiver records the first answer for each
symbol. Retire it permanently on a contradictory outcome for a symbol, or
when all four entries are known and one of the two inputs never changes the
answer. A complete surviving table therefore depends on both inputs. This is
a deliberate assumption about deterministic rules. A noisy label can
invalidate a correct solution.

Rank cues first by the number of directions with at least one surviving
receiver, then by the number with at least one complete survivor. All
unexamined pairs start viable. Within each bank prefer the live pair with
the most filled entries, then the most observations. Break remaining ties
in **reverse lexicographic order** throughout both methods. This puts the
shortcut E/F first and A/B last. Use the leading cue and pair for prediction.
If the patch is unknown or the bank is empty, use that direction's majority
on prior visits, defaulting to zero on ties. Update the directional vote
once per active bank even if it has no surviving pairs.

1. **Challenge.** Query the leading cue and one other cue with a surviving
   direction, cycling in reverse lexicographic order and skipping the leader.
   If none remains, query the leader alone. For each queried cue use only
   the direction observed this scene. Query the leading surviving spatial
   pair and up to three other survivors with the fewest observations.
2. **Greedy.** Query only the leading cue. In its observed bank query the
   leading pair and up to seven least observed alternatives. It can still
   lose the lead if contradicted.

Both have a ceiling of eight messages per scene, 14,336 per run. No
reallocation of unused capacity. Report actual messages, comparisons,
retirements, external feedback and switches. Neither storage nor wall time
is assumed proportional to messages.

## Decision and stopping

Measure each answer before the update. Audit copies of the learner after 128,
512, 1,280, 1,288, 1,312, 1,408 and 1,792 scenes. Exhaust Column 23's 720
orders with the longer gaps and all 64 visible rows, crossing both hidden
values in the negative control. No audit result enters learning. Track
whether alternatives remain possible, even when a preferred answer wins.

For success require **A/B as the only cue with any surviving direction**,
one complete correct pair and no other survivors for each fully visible
direction, and perfect answers in each such direction. With H hidden require
no survivor in A-first and 75% there, with B-first still perfect.
Require the feedback and message limits. First run both methods on both
seeds and both versions of the original stream. **Stop before the extra
challenge if Challenge misses any final criterion**. Report failures and
ambiguity even if prediction is perfect. Greedy is a comparator.

If Challenge passes, repeat both methods on the same scenes with E and F
swapped whenever needed to agree perfectly with A/B through scene 1,280.
Leave everything else unchanged, including the last 512 scenes. The two
orders are then indistinguishable from their evidence until a disagreement.
Require the same final criteria for Challenge. Report which cue actually
led at 1,280. For each run count mistakes over the final 512 and time until
the selected cue is A/B with the correct complete parents and any hidden
direction empty for every remaining update. This recovery time allows
untested alternatives for both methods. Count failure to recover separately.
Only claim faster recovery when both started on the shortcut and Challenge
recovers strictly earlier on every matched run. Record the time to eliminate
all cue ambiguity separately. No changes to thresholds or extra seeds.

Use CPU only. Verify independently from the scene history, receiver activity
and outcomes, repeat the run, and provide a self-contained interactive page.
