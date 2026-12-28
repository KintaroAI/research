# 00065 · Can learned answers become inputs to another layer?

**28 December 2026** · [C74](../00074-frozen-messages/README.md) · [C72](../00072-six-from-start/README.md)

C72's Six solved 128/128 clean stationary XORs with six pair histories
and repeated selection from 24 senders. Can an upper layer find and
combine the right two frozen forecasts among unrelated bits?
[C33](../00033-frozen-tiles/README.md) redirected answers by swapping
intermediate states on new orders. Here the upper layer gets
supervised practice on the exact combinations. Only scenes are new.

## Two fresh layouts

Run seeds **7401 and 7402**. Train C72's Six unchanged for 1,024
Static scenes per layout. Eight receivers predict adjacent XORs of
an unknown ring of eight among 24 fair independent inputs. Freeze
the final eight leaders including their chosen pairs and vote tables.
Always use their actual predictions, counting ties as zero. Keep every
leader even if some fail. Check frozen skill on new scenes before
and after upper training.

On 1,024 fresh independent scenes of 24 raw bits each, define eight
new targets. Target j is the XOR of the **true** bottom answers j
and j+2 modulo eight. These are four distinct raw inputs. Verify all
256 ring patterns. Even though the eight bottom answers have even
parity, no different pair gives the same answer and no raw pair
suffices. Sixteen extra independent fair bits are fresh per scene.
Randomly position the eight messages among these 16 once per layout.
Keep the mapping out of learner code. Run four separate upper Six
learners with identical initial draws, streams of targets and budgets.

- **Learned** receives predictions of the frozen leaders.
- **Oracle** receives the eight correct lower bits. This checks
  feasibility given the same upper training.
- **Resampled** receives the frozen predictions on another independent
  raw scene, replacing all eight together to preserve dependence.
  Learn and test with this broken alignment.
- **Raw** receives all 24 original raw inputs. This tests the limit
  of the same two-input readout on the harder four-input problem.

Each receiver sees all 24 bits at its own level, makes a prediction
and gets one correctness bit. No routing labels or recommendations.
Match two pair checks, six histories and seven rankings every 128
through 896. Count upper work separately from bottom training,
frozen leader reads and testing. This compares representations at a
fixed upper budget. Raw has less total work.

## Checks and decision rules

Keep **512 fresh recipient scenes and 512 independent donors** per
layout for frozen evaluation. Keep raw scenes disjoint across the
stages and evaluations. No probe feedback. Record individual live
mistakes, ties and demotion, block scores and final frozen errors.
Compare both ordinary and common untied live predictions over the
last 512. Record when both intended slots were available and
whether they became the exact leader. A complete path requires
the intended upper pair with table 0110 and both intended lower
leaders correct on their own pairs. Show every failure.

On frozen tests replace just the eight messages by an independent
donor's, keeping the 16 recipient distractors. For Raw replace its
eight relevant raw bits. Separately swap only distractors. Always
judge donor success against the donor's **true** four-bit answer.
On disagreements require both an initially correct recipient
prediction and a correct switch to the donor. Count all disagreements
regardless of original correctness. Report donor accuracy on all
examples and changes where targets agree too.

Apply all of these checks **on each seed**.

1. Both Raw and Resampled must stay within five percentage points of
   chance on late live and final recipient error. Require at least
   1,800 target disagreements in 4,096 recipient predictions.
   Failed controls or inadequate conflicts make the result inconclusive.
2. Require both Oracle and Learned to achieve at least 85% correct
   on recipients and 80% late live, beating each negative control
   by at least 20 points on recipient, late live and common untied
   late predictions. Require at least half of late predictions in
   each common set. Learned may trail Oracle by at most ten points
   on late and final accuracy. Require at least seven of eight
   exact bottom leaders and six of eight exact Learned paths.
   A quarter of the paths left guessing would cost about 12.5 points.
3. For both Learned and Oracle require at least 80% successful
   switches on disagreements and no more than 10% changed answers
   from swapping distractors alone. Require at least 20 points more
   successful switches than for either negative control.

Passing supports learned intermediate messages under supervision.
If Oracle fails, resolve the upper task before attributing failure
to lower learning. If only Learned fails, locate failures by layer.
Do not infer transfer to unseen combinations, a general advantage
at matched total compute or discovery of the task decomposition.

CPU only. Stop on unequal calls, overlapping train and evaluation raw
inputs, invalid paths, drift in frozen forecasts, failed independent
replay or a failed repeat. Recreate stimuli and votes, audit every
score and gate and check the offline viewer. Keep the closed exam sealed.
