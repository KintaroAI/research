# 00053 · Does a temporary winner still predict well after a gap?

**2026-12-27** · [F00066](../00066-delayed-check/README.md)

[F00063](../00063-longer-comparison/README.md) detected every shuffled
change but fired on row 140 of ordered Shakespeare and row 139 of ordered
TinyStories. Test one change. Before committing to a switch, require the
same copy to predict better on later, unseen excerpts with learning off
for that comparison.

## A fixed check for each qualifying copy

Preserve F00063's 27-symbol tables and causal ordering. Count 128 within-row
transitions per excerpt. The slow counts start at 0.5 per cell and never
reset. After 128 completed excerpts, spawn one short predictor each row,
initialized with 512 virtual transitions in the current slow proportions.
All tables score before learning. Every new copy gets exactly 32 scores.

A copy qualifies provisionally if its cumulative gain over the slow table
has **ever** exceeded 64 bits during those 32 scores, even if the gain later
falls. Count each qualifying copy once. At the end of its 32nd update,
freeze both its own counts and that row's updated slow counts for this
check. If its first excerpt is b, inclusive row ranges are as follows.

- Observe and learn on b through b + 31. Save the two tables after b + 31.
- Ignore b + 32 through b + 63 for the check only.
- Compare the frozen forecasts on all 32 excerpts b + 64 through b + 95.
  Begin the new cumulative gain at zero. Confirm only at b + 95 if this
  gain is **strictly greater than 64 bits**. Neither frozen table learns.

The global slow table and all other copies continue throughout both periods.
Keep no raw text in the detector. No source IDs, boundary hints, replay,
threshold search or parameter tuning. Only the first confirmation counts
as the detector's alarm. Continue scoring all candidates through the end
for diagnostics. An unfinished comparison is pending.

## Schedules, decisions and stops

1. Run both directions, Shakespeare then GPT-4 TinyStories (SG) and GS,
   from F00063's original document-order texts. Use 6,144 familiar rows
   then 128 new rows. Compare to the original detector on exactly the
   shared rows. Run both directions even if one fails.
2. Only if **both ordered directions qualify**, repeat SG and GS on each
   of the F00063 shuffles starting at seeds 2701, 2811 and 2841 for S
   with the following seed for G. Keep the same lengths and criteria.
   Run all six if this stage opens.

Every direction must be silent on the first 6,144 rows. The first
confirmation must be on new rows 1 through 128, inclusive, and its copy
must have been born on the new text. A first confirmation in this window
from a copy born on the familiar text is a **late false alarm**. Report
its timing separately and give it no credit toward the gate. Also report
the first successful new-born copy, if any, even after a failed first
alarm. Its earliest possible confirmation is new row 96. Only the first
33 new birth positions can complete this check in time.

Count unique copies crossing on familiar rows. Distinguish rejection by
the change, confirmation by the change, and candidates whose test is still
pending at that point. Show subsequent confirmations and rejections of
old-born copies separately. Report delays, transfer gains, failures and
storage. A confirmation means the prediction advantage persisted on that
test. It cannot establish whether another Transformer should be trained.

## Verification

CPU only, up to three threads. Check exact identity of the F00063 scores
on shared rows, timing and source hashes. Require a second complete replay
and a separate calculation from raw transition prefixes to verify causal
training and validation scores, qualification, gaps, decisions and
boundaries. Allow at most 1e-7 bits of absolute difference in independent
arithmetic and require identical decisions. Stop on mismatch or invalid
values. Archive trajectories and checksums, an offline viewer, tests and
a report, including unopened schedules.
