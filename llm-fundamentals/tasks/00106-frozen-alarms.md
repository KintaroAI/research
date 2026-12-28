# F118 · Can the alarm hear an unfamiliar change?

**28 December 2026** · [Report](../00118-frozen-alarms/README.md) · [F113](../00113-protect-return/README.md)

The frozen originals in F113 already included specialists for the
i/o exchange they detected. Does their winning identity also reveal
changes for which no specialist was deliberately trained? Perhaps
even the best original starts losing more, without a new dominant
winner. Measure these signals before making a decision to save a
copy. No training, learner, backup, suffix evaluation or exam access.

## Fixed streams

Use [F109](../00109-long-absence/README.md)'s four frozen Table originals
at step zero, seed 2701, both SG and GS orders. As in F113 use the last
32,768 ordinary H passages, preceded by the 288 ordinary passages
immediately before them. Monitor through the end after supplying this
history. Keep Plain and insert each of the following changes for
16,384 consecutive passages, reverting to ordinary H afterwards.

- Exchange i and o as a positive control.
- Exchange r and s as an unfamiliar substitution.
- Reverse the letters within every word. Rebuild each normalized
  source story in full and cut the same 129-byte window after reversal,
  so partial words do not identify passage edges.

Start after exactly 2048k + 276 or 2048k + 308 ordinary observations
for each k from 0 through 7. Render the context and all targets.
Record the fraction changed separately for context, first 32 targets
and all 128 targets. The 96 changes share stories, overlapping starts
and trained weights. Report each order and spelling separately.
These conditions do not supply independent replication. Check source
and array hashes, alignment and absence of shared 48-byte substrings
between practice and open probes including the extra H renderings.
No probe scores. Keep the closed exam sealed.

## Alarms

Give the detector only the first 32 target losses from each invited
original for each passage. Use the F113 frozen Table 25 invitation rule,
then repeat with all four invited as a diagnostic for masking. Count
invitations and charged target forecasts in each stream. Cache all four
prefix sums on CPU for this comparison. Reuse the exact same sums
across detectors. Break ties in favor of the lower original index.

1. **Winner** follows F113. At least one identity must win at least
   24 of the latest 32 and fewer than 64 of the preceding 256.
2. **Loss** uses the minimum invited prefix loss per passage in
   bits per character. The latest 32 mean must strictly exceed
   the preceding 256 mean plus five times their sample standard
   deviation (denominator 255) times sqrt(1/32 + 1/256).
   This fixed scale is a heuristic, with no independence assumption
   or nominal false alarm probability.
3. **Either** takes the union at the same cost.

After each observation t = 1 through 32,768, include the current
prefix, without a boundary cue or resets. Only the first alarm can
act. Also count every crossing window and every contiguous run of
crossings, including those after the first. Separate early, first 64,
remaining altered and return observations. Later crossings are
descriptive, including any after the ordinary return.

## Decision fixed in advance

Require **zero Plain or early alarms** and **a first alarm within
64 changed passages in every case**. For onset o this means
o < t ≤ o + 64. No retries or threshold search. Apply to each rule
and invitation policy separately. The main result uses Table 25.
Report delays, misses and false alarms, and contrast winner counts
and loss shifts on the same first 64. Credit a broader detector only
if it passes and catches cases Winner misses. A successful alarm
says nothing yet about saving, serving or retaining a skill.

Check F113 Plain silence and all four Table Winner alarm times
at the two original starts. Require identical invitations and
maximum absolute discrepancy under 0.0001 bits per character per
original prefix against F113's archived full forecasts. Report
any winning index differences. Stop for failed controls, overlap,
nonfinite losses, changed weights or inputs, or failed verification
or reproduction. Audit masks, sampled model outputs, clocks, counts,
controls and decisions independently. Repeat against the reproduced
F109 and F113 archives and compare the complete evidence.

## Preflight amendment before scoring

Reversal preserved disjoint practice and test stories but exposed
eleven exact 48-byte matches between practice and probe passages. They involve
six reversed H probes and seven reversed practice rows across the
entire 65,536, including three rows in the monitored half. Stop here
and exclude H indices **61, 164, 214, 238, 344, 374** (zero-based)
from the open checks for **all four** renderings, keeping 506 paired
H probes and 2,560 old probes. Require disjointness against every
practice rendering even outside the monitored stream. No practice
rows, clocks, archived prefix comparisons, or alarm decisions change.
No predictor forecasts have been computed for F118. The excluded
passages receive no evaluation. Check these exclusions independently.

## Verification amendment after first run

An extra 0.00001 bits per character check on all sampled double
precision prefixes stopped the first audit. The largest difference
against the single precision cache was 0.000011681 in one of 7,264
forecasts. It concerned a losing, uninvited original on a reversed
passage. This is separate from the registered 0.0001 F113 control
limit, which passed. Keep that limit and every alarm rule unchanged.

Retain the failed check in the record. In both fresh runs require
exact sampled replay at the production precision, an alternate
full-passage single precision calculation within 0.00001, and
double precision differences below 0.0001 for every sampled score
and below 0.00001 on every chosen score. Identify all differences
exceeding the original extra check. Substitute **all** sampled
double precision scores simultaneously, requiring identical winning
indices and every crossing flag for both invitation policies. Verify
the new evidence against the first run apart from its source ID.
This change to verification follows inspection of the discrepancy.
