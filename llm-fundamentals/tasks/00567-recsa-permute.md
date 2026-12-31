# F579 · Does the guarded lookup help from the first word back?

[F575](../00575-recsa-defer/README.md) cut calls on original
TinyStories and saved most of the benefit on interrupted endings.
But those endings started 32–96 tokens after a return in a curated
long story. The context was also constructed around a chosen
sentence break. Test a harder situation. Start scoring immediately,
independent of story and sentence boundaries, over the other end
of the open [F567](../00567-recsa-tape/README.md) report stream.

## One transposition and a matched removal

Use F257 open report IDs with the same tokenizer, frozen F564
reader and locator. No closed exam or changes in weights. Index
the first 15,744 of the 15,873 previous IDs, then forecast 512
positions at a time. Start at zero-based ID 1,146,880. Take
1,536 consecutive disjoint windows of 512 forecasts. Reserve the
32 just before these as pilot only. Earlier history and pilots
must be beyond the end of F567 scoring. In each successive group
of 384 reporting windows assign a permutation of offsets 0 to 383
using NumPy default_rng seed 5791. This chooses the evaluated
128-position span C for each window. Use deterministic offsets
0,12,...,372 for the pilot.

* **Intact** is the untouched text. Immediately before C in
  reading order are a 4,096-token stretch B, then the 128 IDs A.
* **Interrupted** swaps A and B. C now resumes after a 4,096-token
  interruption. The set of IDs and the order inside each piece
  remain unchanged. This can split words as well as sentences.
* **Removed** replaces only A in the interrupted history with
  the 128 IDs immediately preceding the entire input window.
  The observed recent history at return remains the same.

Build independent windows with the real preceding text and no
state between windows. The last 512 positions are predicted
sequentially, each actual previous ID visible. Positions before
C contribute to calibration and cost. The reader receives no
position of A, return flag, gap duration or placement identity.

## Predictions, costs and tests

Keep F574's protected paths, including .05 initial probability
on the challenger, the original filter clocks, F572 full votes
with sentinel padding and near votes. Measure F575 Original,
Four (primary), Two, Positive, Tail, Pace and Never. Never is
GuardCopy. The first question is whether Four saves .005 bits
per ID versus Never on C under interruption and .005 after
subtracting the same difference on Removed. Require positive
lower 95% endpoints. Apply the same criteria to the other
schedules as diagnostics.

For deployment also require at least 80% of Original's
source-specific benefit with positive Original benefit, no
more than .002 bits per ID extra over Anchor on intact C, and
a reduction of at least 75% of Original's calls on unedited
complete forecasting windows. Test paired nonnegative margins
including lower endpoints. Point failures are negative, interval
failures alone inconclusive. Report all call rates, harm, source
contact in C, savings in each consecutive 32-token part, and
savings by return offset quartile. A source contact requires
an issued lookup at or after return within C whose 128-ID window
overlaps A. Overlap is a diagnostic. Repeat 5,000 circular paired
resamples with blocks of 64 consecutive windows (32,768 tokens)
and seed 5792. The windows can overlap in the earlier text.

Require hashes and aligned earlier control, supplied memory
utility in the existing capability pilot, matching histories,
coverage and timing invariants, a fresh transposed pilot with
hidden suffix perturbation, probability bounds, clock and
decision fixtures. Recompute in a fresh process. Independently
check transpositions, targets, selected tree paths, forecast
prices, votes, mixture outcomes, calls, intervals and decisions.
The earlier corpus has other open development uses. The new
positions did not enter F567's scoring. No speed claim.
