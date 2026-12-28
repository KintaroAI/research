# 00095 · Did the starting inputs or the start time change relearning?

**28 December 2026** · [C104](../00104-fixed-start/README.md) · [C100](../00100-rule-return/README.md)

In C100 Mixed, checking the saved rule avoided 23 wrong
restorations. It also cost 1,148 live upper errors on the
new rules. Recall restarted from B immediately after rejection.
Blind restored A anyway and began learning from A’s inputs
after another alarm. That changes the four opening inputs as
well as the reference scene, timing and practice examples.
Which part explains the loss? The known gap is diagnostic
evidence. Repeat on an independent continuation before
recommending any policy.

## Intervention

Replay the pinned C100 inputs and actual frozen states on 28
layouts sharing four upper networks. Eight lower XOR or XNOR
cells each have two learned XOR readers. Two opposite senders
previously learned B while saving A. Retain the four branches,
1,280 four-flip scenes, hidden onset and 512 fair tests per
layout. In **Mixed** one sender needs A again and the other
needs a new rule. **Novel** replaces both. **Return** brings
back both and **Stay** keeps B.

Keep the C100 sender, messages, four usable checks, sign
reference, C95 practice and stopping rule unchanged. A check
compares saved A to local evidence from the current prediction
and reader reports. A non-rejected A is deployed the next
scene. A subsequent alarm with the slot empty opens practice.
A rejection opens practice from the decision scene instead.
Practice always starts predicting on the next scene with six
empty pair histories on four inputs. Only the seed pair and
therefore the padding with the two lowest other IDs may change.
Use the local reference bit at the actual practice opening.
Never transfer table votes into practice.

| Policy | On a verification mismatch | Inputs for the next practice |
|---|---|---|
| Recall | Reject | Current deployed pair, B after rejection or A after restoration |
| CheckA | Reject | A |
| CheckB | Reject | B |
| Blind | Restore | A |
| BlindB | Restore | B |

A and B mean the stored and currently deployed pair when
verification starts. Reserve one extra local pair ID per sender
in every arm. Capture it before deciding, keep it even across
restoration and clear it at the next practice opening. Copy
labels are explanatory only. No sender sees the case, switch
time, role, trial outcome, lower labels or another rule’s ID.
Use the same two checks when verifying or practicing and one
when idle. Charge requests, checks, learning and storage.

## Causal checks and controls

Require exact C100 Recall and Blind histories, opening times,
scores and logical costs. In Mixed verify each returning sender
passes and stays correct without practice. For each new sender,
the policies must match through the four checks. Holding the
decision fixed and varying the input IDs must preserve all
predictions through practice opening, including the alarm time
and anchor bit. At fixed IDs require identical initial inputs
even when onset differs. Follow all four paths to release.
Check that an identical decision and opening yield identical
histories. No externally supplied clock drives the learner.

In Novel the practice of one sender could affect the other’s
alarm. Run the same whole-network policies. Also change the
starting pair policy for just one holder of a saved rule at
a time, chosen before practice, keeping all other policies at
their baseline. CheckA and CheckB use Recall as that baseline,
BlindB uses Blind. Require identical histories through that
sender’s opening against the baseline. Score only the chosen
sender’s two readers for this matched comparison. Report
network differences separately. Do not attribute an unmatched
network contrast to starting inputs alone.

For **Fresh**, repeat Mixed on the same layouts, switch and
rules with a new four-flip continuation and distractors. Start
at C100’s first raw vector, draw four new distinct flips for
the first and every subsequent scene using Python Random with
seed string `fixed-start-{layout}`. Reuse the C100 tests.
Before any decisions discard the entire proposed continuation
and redraw if it intersects any reserved probe input. Keep the
draw count. Only the walk is new. No fresh layout claim.

## Decisions before seeing new outcomes

The primary outcome is live errors on the new sender’s two
upper answers from the change through scene 1,280. Use earlier
12 and later 16 separately. Count attempts, pre-practice errors,
errors on the common first 128 paid practice scenes, remaining
practice, final identity, sign, first 32, last 256, frozen errors
and collateral effects. Verify the actual paid horizon and show
differences on the shared number of attempts and the excess.
Credit one common sign reversal per cycle.

In original Mixed the 23 rejections account for the whole
observed Recall minus Blind gap. Require that identity. On
these same senders define two exact additive paths for that
gap with positive values favoring the original Blind method.

- Change inputs first. CheckB minus CheckA estimates the
  starting-input cost at the checked opening. CheckA minus
  Blind estimates the timing cost at A.
- Change timing first. CheckB minus BlindB estimates the
  timing cost at B. BlindB minus Blind estimates the input
  cost at the later opening.

Call one contribution dominant only if it explains strictly
more than half of the positive gap in both paths and both
groups. Otherwise leave attribution mixed. Half requires a
majority that survives reversing the order of the two changes.
Timing here includes the temporary use of A, the new anchor,
the shifted sequence and downstream stopping differences.

Test the same signed contrasts on Fresh rejections. Claim
a transferable preference for A over B or the reverse only
if it reduces live errors at both timings in both groups on
both walks, with at least one rejection in every group. Apply
the analogous rule for timing at both pairs. Require no extra
late, test or collateral errors for a recommendation. Report
differences on all cases including false matches separately.
Do not tune the schedule, evidence threshold or release rule.

Stop on failed baseline replay, broken matching, feedback
leakage, budget or score mismatch, failed independent audit
or non-identical repeat of histories, metrics or viewer.
CPU only. All probes are open.
