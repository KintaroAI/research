# 00088 · Can a saved skill participate soon enough?

**27 December 2026** · [F100](../00100-backup-access/README.md)

Isolate access. Keep the weights, stored backups and learning histories from
[F98](../00098-rolling-backup/README.md) and [F99](../00099-lock-map/README.md).
No updates, deletion, replay training, new seeds or closed exam. All changes
affect only probability assignment or availability at prediction time.
Use the two archived orders from seed 2701. Never give a deployed rule a source
label, switch boundary or future score. These streams are matched, not independent.

## A. When to activate a backup

Replay the two moving forecasts and the saved parent from F98's Vote from 16,
unchanged across arms. Check all 12 cases. **Always** reproduces that router and
**Never** reproduces Share. Start each policy from the original pair's carried
probability before the first G prefix. The backup is available only after excerpt 16.
Switching chance stays 1/256 per target. On waking, split the moving sibling's
current mass evenly between the two. On sleeping, merge it back. Keep all other
probabilities. The moving pair can also track Never using the same predictions.

- **Check** starts asleep. Check on eight consecutive targets in every 32 after
  the save. If asleep, pay for the eight backup forecasts without letting them vote.
  If awake, use the same eight forecasts for both tests and votes. After the eighth
  target, enable voting for the following 32 targets if the backup alone beat
  Never by more than 0.03 bits per character on those eight. Otherwise sleep.
  Keep the posterior when staying active. Exclude off-schedule backup scores.
- **Clock** lets the backup vote on the first 16 targets of each 32-target cycle,
  irrespective of performance. The 50% budget is an upper bound for Check to beat.
  Use cycle offsets 0, 8, 16 and 24 for both rules. Check windows start at the offset,
  with no unfinished cycle before the save. Average the four phases equally per case
  and report the worst phase. F98's 32-update decision missed both switches with
  eight changed excerpts. Here use a shorter clock within a 128-character return.
  Check and Clock have a shared ceiling, not necessarily equal realized costs.

Replay the entire recorded history. Continue the same clock, voting state and
probabilities into each of 32 alternative G, 32 S and the first 32 transformed
held-out H excerpts independently per case. H is a no-change control. Score
cumulative returns at 8, 32, 64 and 128 characters. Report stream H costs,
check and vote counts including dormant probes, and harmful votes. Count a harmful
decision when an enabled full 32-target window within H costs more than 0.03 over
Never on those targets. This is a paired comparison, not a causal attribution to
one wake. Also report how often the backup actually begins voting on a G return.

Require 128-character mean loss on each of G, S and H and stream H mean within
0.03 of Always in every case. Require at most half as many backup target forecasts
as Always over stream H per case, with return costs reported separately. To prefer
Check to Clock also require lower mean G loss on the four i/o cases and no more
backup forecasts on stream H across all cases. Check that removing the parent
actually costs more than 0.03 on G in the four conflicts, else that comparison is
inconclusive. Target counts are logical costs. Computing context for sparse Transformer
calls and caching keys may cost more. All policies store the same backup.

## B. Does carried probability delay an intact predictor?

On F99's Frozen, Lock + vectors and Full for six matched cases, reconstruct the
three per-target losses using saved online branch traces and frozen inference.
Reproduce all original carried priors and mean first G returns. Compare these rules.

- **Carry** uses F99's original three-way filter and ¼, ½, ¼ starting weights.
- **Reset** restarts at those weights for each alternative G or H passage after
  ordinary Carry history. This is an equal-family diagnostic with a known boundary.
- **Diffuse** blends 1/32 of those starting weights into the predicted prior
  after every ordinary transition, during both the entire incoming history and
  each evaluation. It receives no resets. The time scale matches the first quarter
  of a return. All three models forecast every target.

Use F99's 32 G passages and the first 32 held-out H excerpts in the same spelling
as the incoming history. Measure both at the same cuts as A. On each of four
exchanges for each learned branch require positive 128-character G improvement
over Carry and mean G loss at most 0.03 above the original Frozen Carry control.
Report same-policy Frozen gaps too. Require H continuation and online cost within
0.03 of the same branch with Carry on every case including plain text. Check
plain G costs as well. If Carry's original short-return failure cannot be reproduced,
stop. Interpret Reset separately. Its gain isolates the effect of changing initial
probabilities on fixed predictions and does not establish a deployable solution.

## Checks and limits

Pin source files and verify priors, passage alignment, cost accounting, inactive
predictions and action timing with independent scoring. Stop on any mismatch,
nonfinite costs or mutated weights. Keep failures, including phase sensitivity.
Stop after these two matched analyses. No threshold selection on these results.
