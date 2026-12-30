# F384 · Decide how to order messages without a gap flag

Can we use [F354 Split](../00354-subword-relative/README.md)
when fragments touch and [F379 Link](../00379-subword-arrange/README.md)
when words are missing? A model reading a shuffled collection
need not know which task it faces. Freeze both readouts and the
single writer. Use the strength of the local forecasts to decide.

## A different collection

Take the 3,840 report stories from [F376](../00376-subword-width/README.md).
This panel has measured passage lookup and continuation before.
It has not been used for choosing the order of these fragments.
Use the first 224 subwords of each story window and F359's same
starts, shuffles, lengths and sentence heuristic. Add the F366
gaps of 8 and 32 subwords. Skip the sentence panel only if
fewer than 256 are eligible. No filtering on model output.
The primary pair takes 16-ID pieces starting at zero-based
offsets 32, 48, 64 and 80 for touching text or 32, 64, 96
and 128 for gap 16. A piece contributes its single F354 message.
Neither reader gets a date, a gap, a story ID or any other piece's
source positions. Score all 24 orders with each reader.

Establish the rule on F348's 512 pilot stories, untouched by
F379's ordering evaluation. For each pilot story create both
touching and gap-16 tasks exactly as above. For Split, add the
three directed edge scores in a path using F359's standardization
and **student** targets. For Link, sum F379's four position
and three pair terms. No fitting the tree, its heads or Link.

## Two ways to use the readers

* **Switch** uses the highest raw path score under Split as a
  cue. Among the distinct scores on the 1,024 pilot tasks, and
  the next representable number above the maximum, select the
  threshold giving the most correct predictions of whether the
  pieces touch. Ties favor the lowest threshold. Use Split at or
  above the threshold, Link otherwise. Calibration uses distance
  labels from window construction. Only the frozen readers'
  output is used at test. Include reversed choices and a control
  rotating decisions by one entry after shuffling all primary
  tasks with PCG64 seed 3841. For each panel separately, also
  rotate the choices by one row within that placement.
* **Blend** uses a fixed weighted sum, scaling each reader by the
  RMS of its centered scores across all 24 paths and both pilot
  placements. Center separately within each question. Select
  the weight on Split among 0, .05, ... 1, maximizing exact
  pilot orders over both placements. Favor the lowest weight in
  ties. Also give a fixed half of each and each reader alone.
* Show the results when told the true gap, and when allowed
  to choose the correct order if either reader found it.
  Both access privileged information. These are references only.

## Decision

Weight the two primary placements equally. Switch must choose
the distance correctly at least 80% of the time and deliver at
least 50% exact orders on touching text and 15% at gap 16.
Require it to stay within three points of Split on touching and
two points of Link on gapped questions. The equally weighted
average accuracy must beat each reader alone and the shuffled
decision control by at least two points, with a positive lower
95% paired bound against each. A point miss is negative and a
bound-only miss is inconclusive. Report all comparisons with
Blend and half as diagnostics and keep both even if one does
better. Use F359's 5,000 paired draws by story for all bounds.
Include links, precedence, first and last accuracy, reader usage
and exact readback.

Require F379's primary success. Match its saved path scores
and choices for both readers on touching and gap 16. Check input
and calibration disjointness by full window. Verify the student
is frozen, all primary messages reach 99% exact on pilot and
report and the rule uses no true order, distance or input row
numbers at inference. Test equal scores, endpoints, known
choices, shuffling, bootstrap and decision thresholds. Replay
the complete report, verify input layouts, paths, calibration
and aggregate scores independently on CPU. Allow one hour per
command and 110 minutes overall, GPU 0. Stop inconclusive for
unusable prerequisites or invalid replay. Use only open data.
