# F00125 · Can a rolling loss check remove the timing failure?

**Plan · 28 December 2026** · [Report](../00125-rolling-loss/README.md)

In the first [F123](00111-notice-style.md) runs an increase
in loss promoted the right copy 44 passages into both Early
mixtures. Starting the mix 32 passages later made the same
test miss both times. Neither ordinary control fired. The
independent repeat is pending. Did the useful signal disappear
between checks?

## Change one clock

Compare **Rolling** to Loss in F123. Use exactly the same
threshold and the same sequence of 64-passage temporary
snapshots up to intervention. Check the most recent 32 records
against the preceding 256 **after every passage**, starting
at 288. Measure the last 96 targets as before and use the
earlier mean plus five sample standard deviations times
sqrt(1/32 + 1/256). Promote after the first strict crossing.
Nothing changes in the passage just scored. Use the latest
snapshot, at 64 times floor((decision minus one)/64). Do not
delay to the end of the block, even when the snapshot has seen
part of the new style. Cease monitoring on promotion.

Use each full F123 Early and Late stream once. Repeat the
Plain alarm test on its single-learner trace without acting.
Compare to the archived Loss, Single and Permanent forecasts
and decisions. Preserve the F111 Most initial states at 32,768,
SG and GS, seed 2701. Before promotion the learner gets every
update. Afterward use F122 Winner with the inherited optimizers,
clipping, effective 0.0001 rate, same causal equal mixture
reset each passage and the same practice opportunities. Never
supply style labels, change times or feedback from tests. No
replay. Keep the closed exam sealed.

## One new ordering

Leave the 4,096 extra story passages in their original order.
Place the same mix after 4,068, a different block phase.
Move intact rows of the 8,192 mixed passages by NumPy
default_rng(1252701).permutation(8192). Leave the 4,096
ordinary return rows untouched. End with the remaining 28
extra stories. Shuffle flags with the rows for scoring only.
For a plain control use the corresponding original F109 H
rows in place of Shakespeare and the identical permutation.
Train Single, Permanent, Loss and Rolling from opening on
this order, called Fresh. For the plain control use a single
learner and record both alarm times. Fresh changes order
and phase, using the same material and tests. It adds no new
independent training seed.

## Decision before scoring

At opening, end of initial H, after 256, 2,048 and 8,192
mixed passages and after the final H return, use F123's open
tests on the 506 held passages from each style. Score every
live phase and both mixture components. Separate promotion,
storage and computation. Count threshold checks, forecasts,
updates, assignment flips and actual target losses. No
additional network forecasts are required for monitoring
Loss or Rolling. Verify common histories up to the first
different decision.

Require every offset and order separately for Rolling using
the F123 gates. No early or Plain trigger. Detect within 128
passages. Gain 0.03 bits per character or more on Shakespeare
from before mixing to the end of mixing, lose at most 0.03
on it after return, and stay within +0.03 on ordinary stories
of the pre-mix score at both endpoints. Require final Shakespeare
to beat Single by 0.03 and final stories within +0.03 of Single.
Match Permanent within +0.03 on both final tests. Also match
both controls within +0.03 on live mix, each live component
and return. Require fewer live target forecasts than Permanent
for a saving.

Only credit a timing fix if both F123 misses now pass and the
two earlier successes still pass. Score Fresh separately before
drawing a robustness conclusion. A missed alert, an earlier
false positive and a failed split after an alert are distinct
outcomes. No changes to the threshold or backup age. Stop on
data, budget, start, clock, assignment or forecast mismatch,
nonfinite output or failure to reproduce. Check independently,
repeat with reproduced inputs and preserve negative findings.
