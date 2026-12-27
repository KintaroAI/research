# 00017 · Can the prediction switch before a connection retires?

**Date** 2026-12-27

[Column 25](../00025-noisy-feedback/README.md) kept the right receivers
alive with 1% bad feedback. Its caution also preserved a previously perfect
shortcut. With clean feedback, changing to the right rule took another
68–153 scenes after that shortcut broke. Try one shorter timescale for
choosing the current predictor while keeping the same lifetime counts
and retirement rule.

## Why a switch may be insufficient

Recounting the Column 25 Votes messages through scene 1,280 in the perfect
shortcut test, we found that all four visible runs still had 14–15 viable
cues. A/B had the right B-first pair, cells 3 and 4. Its leading A-first
pair was 2+3 on both seed 0 runs, 5+6 on seed 1 clean and 3+5 on seed 1
with flips. All four missed the required 1+2. With the first rule partly
hidden, only A/B and E/F remained viable. Measure when the learner first
predicts through A/B and when the selected parents actually become correct.

## A change only to temporal ties

Compare **Votes**, the [Column 25 model](../dev/noisy_feedback.py), with
**Duel**, which changes the policy for resolving ties in the cue ranking.
Use the same 1,792 scenes, seeds 0 and 1, visible and hidden first rules,
clean and 18-flip feedback, and all seven exhaustive clean checkpoints.
As before, A before B means AND of cells 1 and 2 (or an independent hidden
bit replacing cell 2). Otherwise the target is NAND of cells 3 and 4.
Reproduce the prior Votes decisions, traces and costs for every admitted
previous condition.

Keep all 15 cue comparisons, spatial priorities and the rotating challenger.
The rank of a cue is its number of directions with a surviving receiver,
then its number with a complete two-input table. Each consulted cue can
query up to four pairs in its observed direction. Each predicts from its
leading pair before feedback, using the usual directional fallback on an
empty bank or a tied or unseen patch. Only the incumbent's prediction goes
to the world. Use the single returned correctness bit to infer the reported
answer for both, including any flip. No extra messages for duels.

* Votes always breaks remaining cue ties in reverse lexicographic order,
  favoring E/F over A/B. Duel uses this order initially and whenever the
  incumbent falls below the best rank. Otherwise the incumbent keeps
  predicting while tied for best until a challenger wins a duel.
* Count only meetings where both participants tie for best before and
  after the ordinary vote updates. On a disagreement, if the challenger
  predicts the reported answer, mark that cue with the current scene
  number. A second such win against the same incumbent within 64 scenes
  (difference at most 64) promotes the challenger for the **next** scene.
  A disagreement lost by the challenger clears its mark. Agreements leave
  unexpired marks alone.
* Expire marks after 64 scenes. Clear a cue's mark when it drops out of
  the best rank and all marks when the incumbent changes. Use only one
  timestamp per challenger, with no stored scenes. No cue names, trial
  phase or noise information enter the duel. Retirement stays permanent
  at the Column 25 threshold of `3 + floor(n / 32)` minimum contradictions
  across all ten two-input functions.

Changing the incumbent can change which banks get queried on later scenes.
Compare the complete tie policies under the same ceilings, one external
bit and at most eight pair messages per scene. Report actual messages,
switches, promotions and promotions to cues other than A/B. Do not
attribute a difference to the second win alone.

## Gates in order

Every gate requires the final Column 25 criteria for Duel in **each** case.
A/B must be the only surviving cue. Require just the correct complete pair
and perfect clean test answers in each visible direction. If the first rule
is hidden, require no surviving pair there and 75% in that direction. Require
at most 53 additional true prediction errors over matched Votes across all
1,792 scenes in each case. Record every failure, even with high accuracy.

1. **Original.** E/F agrees with A/B with probability 7/8 for 1,280 scenes,
   then all marker orders are uniform. Require all eight cases to pass
   before proceeding.
2. **Perfect shortcut.** Use the Column 25 version where E/F agrees perfectly
   with A/B through scene 1,280, followed by the identical final 512 scenes.
   Require all eight cases to pass. Require stable correct selection by
   64 further scenes with clean feedback and 128 with 18 flips. Also require
   strictly fewer mean true errors over the last 512 predictions than Votes,
   separately at each dose, equally weighting the four cases. Stop here
   if any criterion fails.
3. **New noise dose.** Only after both passes, compare both methods on
   both streams with 36 flipped bits (about 2%). Keep the original 18
   one-based positions per seed and add 18 more using
   `Random(26000 + seed).sample(sorted(set(range(1, 1793)) - original), 18)`.
   This approaches the known 3.125% long-run allowance without retuning.
   Apply the same final and total error limits to the eight new cases and
   require stable selection within 128 scenes of the perfect shortcut ending.
   Report this confirmation separately.

Stable selection is the first completed update after which A/B and its
correct complete visible tables remain selected, with the hidden direction
empty when applicable. Other alternatives can still be viable. Count delays
from 1,280 with a minimum of zero. Failure to stabilize misses the deadline.
Record the first use of A/B to predict after the shift, time to eliminate E/F
and the remaining alternatives, and the leader and A/B parents at 1,280.
Claim faster recovery only on matched cases where **both methods led with
E/F at 1,280** and Duel actually stabilized sooner. Report other starts
separately. Use true errors for scoring, and only the potentially corrupted
bit in learning. No replay, tuning, additional seeds or manual pauses.
Use CPU only, independently replay all decisions and repeat for
reproducibility. Provide a self-contained interactive page.
