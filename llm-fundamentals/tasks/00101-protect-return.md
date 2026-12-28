# F00113 · Can a change in frozen winners protect a newly learned skill?

**28 December 2026** · [Report](../00113-protect-return/README.md) · [F111 plan](00099-one-learner.md)

[F96](../00096-early-branch/README.md) showed that a late backup can
be useless. [F98](../00098-rolling-backup/README.md) lost useful
parents at an early decision. [F109](../00109-long-absence/README.md)
saw ordinary story performance improve during prolonged learning
while old spellings broke. Can a frozen part of the network tell us
when to protect what the learner recently acquired?

## Hold the actual updates constant

Start from [F111](../00111-one-learner/README.md)'s Most trajectory
after 32,768 H passages in both SG and GS. Its outcomes and F112's
access results are unknown at design time. Keep F107's four original
predictors and F102 Table 25 frozen. Continue one moving learner on
F109's remaining 32,768 rows in order. Use the same optimizer, learning
rate and one prequential update on all 128 targets per passage. Never
train on a backup, old text or a test. The exam stays sealed.

- **Plain** leaves the whole stream unchanged. Check against F111.
- **Early** and **Late** exchange i and o for 16,384 consecutive
  passages after 276 and 308 additional ordinary passages respectively.
  Then ordinary H returns. These offsets give two positions within a
  64-update clock. Their data mostly overlap. No labels, spelling or
  boundary cues enter any decision. Give all detectors a common
  history of the last 288 frozen winners before the study. The start
  of monitoring is supplied. Do not infer readiness to start a trial.

## One optional backup

Score the best original on the first 32 targets among the two or four
invited by Table 25. Count the winning original's identity, including
if it loses to the moving learner. Trigger the first time any one
identity won **at least 24 of the latest 32** and **fewer than 64 of
the preceding 256**. Test after every new observation, using the
current prefix. A saving decision takes effect after the current
update. No further trigger after keeping a backup.

- **Recent** keeps the newest 64-step snapshot present at that
  trigger, including the current step if it falls on the clock.
  Take the first at the start of monitoring. Replace this inactive
  slot on schedule until kept. If no alarm fires it never answers.
- **Now** saves at the very same trigger after updating. No preceding
  snapshot. The difference estimates how much earlier storage matters.
- **Trial** snapshots every 64, starting at zero. At the end of each
  block keep the snapshot permanently only if the moving predictor
  beat it by more than 0.03 bits per character on average over the
  last 32 pre-update suffixes. Otherwise replace it and try again.
  This is a periodic, label-free incoming advantage control.
- **None** has no backup. **Store** keeps the first snapshot and
  uses it from the first passage. It cannot release capacity.

All arms keep training the same learner. Simulate policies by replaying
forecasts on that one path. Never read future scores for decisions.
Charge calls for triggers, trials and serving. Report writes, peak and
lasting capacity. Keeping a slot ready for the next trial is a real
cost even on Plain. Logs and frozen probe batches are evaluation work.

## Test actual access

Let the best original compete with the moving predictor and any kept
backup. As planned in F112, the best of the latter two must win the
32-target prefix by **more than two bits** over the original. Ties
between moving and backup go to moving. Score the remaining 96 real
targets with true preceding characters. Also report zero hurdle on
frozen tests. Compare deployed suffix losses online and in the first
64 passages after each switch. Count backup victories and the benefit
of its presence versus None on exactly those passages.

Freeze before the first change, just before the return, and at the
end. Plain uses Early's measurement times. Use the six old probes
and H of F109 plus H with i and o exchanged. In a preflight check no
48-character string was common to the new rendering of the practice
rows and any test, or to H with exchanged spelling and ordinary H
practice. Recheck in the runner. Scores on different spellings of
these same passages are paired. The old transfer checks include the
original two shorter End probes. Report original-only, moving-only
and backup-only forecasts. Also measure how much a perfect choice
of moving or saved could help, without using that oracle to decide.

## Decision before running

Use Recent at the two-bit hurdle. Require all four altered streams
to pass, with no lasting backup on either Plain stream.

1. Detect during the changed interval. For Plain report false alarms
   at any time. Before the return, reduce respelled H loss by at
   least 0.03 relative to the same policy before the first change.
   Stay within +0.03 of None on that test and across the changed
   stream. Preserve ordinary H within +0.03 of its pre-change loss.
2. At return, compare on the same first 64 ordinary passages against
   Store. Stay within +0.03. On each old probe at both the middle
   and final endpoints require loss within +0.03 of the four originals.
   Report inherited failures at the opening separately.
3. Claim useful protection only when None loses more than 0.03 on
   ordinary H at the middle endpoint and Recent beats None by more
   than 0.03 there. Claim an advantage from earlier storage only
   if it also beats Now by more than 0.03 on that test in all four.
   Use identical gates for comparison arms where applicable.

Measure loss of respelled H after the ordinary return relative to
the middle test. No claim of two-way retention unless both spellings
remain within 0.03 of their respective learned references. The learner
continues writing to the same weights in this comparison.

Stop for overlap, nonfinite scores, changed inputs or models, unequal
moving trajectories within a case or failed reproduction. Check the
policies independently and repeat both orders with clean inputs. One
seed, two orders, one pair of spellings. No threshold search.
