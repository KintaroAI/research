# F00114 · When can the second predictor stop?

**28 December 2026** · [F112](../00112-guarded-access/README.md)
kept old loss within +0.01042 bits per character by predicting every
continuation with both an eligible original and a new child. A single
choice based on the prefix alone missed the +0.03 limit. We want to
recover at least half the extra 96 suffix predictions without losing
the old skills or the new H gains.

## Decision before scoring

Use F111 Most at 65,536 H exposures, seed 2701, both orders and the
same Table 25 prefix contest as F112. Freeze all models. After the
first 32 targets, the best eligible original faces the updated copy.
Start the next 96 targets with equal mass on each. Update by observed
likelihood, with zero switching, as in F112 Adaptive.

**Odds** stops using the trailing predictor the first time the leader
has at least 256 to 1 posterior odds. Require eight cumulative bits
of evidence **within the suffix**. Predict the crossing character
using the mixture. Only the following characters go to the leader.
No reopening. Keep both to the end if evidence stays inconclusive.
The weights describe two competing sequence likelihoods. The nominal
minority mass at that cutoff is at most 1/257, leaving room for some
miscalibration given the roughly 1.8 bits per character cost of using
a lone challenger on the worst old skill in F112. This heuristic
gives no guarantee against a costly late reversal.

I predict fewer than half the 96 dual predictions on average and
changes under 0.01 bits per character on each probe relative to
Adaptive. F112 suggests a possible failure. Strong evidence from
part of a passage can favor the wrong predictor for the rest.

| Rule | When to commit and whom to keep |
|---|---|
| Adaptive | Keep both for all 96 targets |
| Odds | Keep the leader after the first eight-bit lead |
| Reverse | Drop the leader at the same time as Odds |
| Fixed | Keep the leader after 24 suffix targets, one quarter |
| Clock | Keep the leader at a fixed duration estimated from development |
| Random | Keep the leader at a random duration drawn from development |

Use posterior evidence only through the commitment time. Keep the
original on a tie for the scheduled controls. Include F112 Original,
Current (all four F109 Table learners at the end), Plain and Guard.
Repeat with F111 Least as a transfer control.

For each order and challenger, take Odds durations on the 3,072 F112
development passages, using 96 for no early commitment. Clock uses the
nearest integer mean, halves up. For Random, repeatedly permute these
durations with seed 2947 and separate order and arm indices. Assign the
resulting schedule in row order to the two later sets. Evaluate Clock
and Random only there. Neither uses test inputs to set its times.

## Measures and cost

Score suffix log loss in bits per character. Count early exits, their
directions, reversals where the dropped predictor would have done better
on remaining targets and individual passages exceeding Adaptive’s one-bit
bound over the better full expert. Report mean costs, including both
prefix predictions already available at the start of the mixture.

Let k be the number of eligible originals and d the number of suffix
targets with two forecasts. The challenger always supplies a prefix.

- Reuse both prefix states. Charge 32(k+1) + 96 + d positions.
- Re-read both prefixes once, as in F112. Add 64. This assumes subsequent
  incremental execution. Plain and Guard re-read only the chosen prefix.
- With no state caching for suffix generation, count the neural positions
  in a full context per target, summing 32+i for each step i from 1 to
  96 for the surviving predictor and 1 to d for the second. Add the
  32(k+1) selector cost.

These are forward-work estimates, independent of elapsed time. This
experiment archives both full forecasts for causal replay. Fixed and
Clock have deterministic dual suffix cost per passage. Report any
compute mismatch with the controls.

## Gates fixed for F111 Most

For **each** set in **each** order require all of the following.

1. Mean d at most 48. Release at least half the second suffix.
2. Every old probe within +0.03 of Original, H at least 0.03 better
   than Original and within +0.03 of Current, as in F112.
3. Loss on each probe, including H, at most 0.01 above Adaptive,
   slightly less than one bit over a full suffix.

Apply the same tests to the controls where defined. Judge Odds by
all six order and set combinations. Only claim a timing advantage
over the two development-based controls if on the new set in both
orders mean d is within two targets of each and Odds has a strictly
lower maximum excess over Adaptive across probes than both. Otherwise
the timing comparison is inconclusive or unfavorable. Report 95%
paired percentile intervals for the per-probe differences between Odds
and Adaptive using 4,000 passage resamples and seed 2948, shared across
orders, arms and paired spellings. These are exploratory.

## Inputs and checks

- The two F112 sets are prior evidence. Verify the overlapping decisions
  and scores using archived losses. Add a new held-out set of 1,024 S,
  1,024 G and 1,024 H bases with the first two rendered in ordinary and
  exchanged i/o spelling. Use sampling seed 2946, Gutenberg 100 on the
  F101 grid and TinyStories data07, one offset per story.
- Exclude all shared 48-character windows against the F112 inputs, the
  history used there (F64, F101, F102, F107 and F109) and other new
  passages, including the paired rendering. Require distinct normalized
  stories, also against the F112 data06 selections.
- CPU only. Use double precision for new forecasts and score the F112
  controls on the same precision within each set. Verify all masks,
  stopping times, causal suffix losses, clocks, costs and decisions with
  a separate scorer. Repeat from the independent F109 and F111 training
  reproductions. Stop on input or control mismatch, leakage, nonfinite
  loss, state mutation or failed reproduction. No training, threshold
  search, sample replacement or closed exam.
