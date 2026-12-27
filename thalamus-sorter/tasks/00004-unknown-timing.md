# Task 00004 · Local evidence under unknown change timing

**Date** 2026-12-27

**Status** Complete. See the [results](../00030-unknown-timing/README.md).

**Experiment** [ts-00030](../00030-unknown-timing/README.md)

## Question

[ts-00029](../00029-hidden-neighbors/README.md) found real parents by taking absolute
correlations in two consecutive windows. Their boundary coincided with the density change.
Can a local score find the same kind of connections when changes have an unknown phase,
variable spacing and unequal durations? Does the order of the very same observations matter?

## Fixed design

Two CPU runs with seeds 30001 and 30002. Each constructs one fresh 64-site ring. Shuffle sender
and receiver addresses separately. Each receiver depends on its two physical neighbors on the
input ring. The learner gets neither locations nor rule labels. Fit from scratch on 512 paired
input and result rows. Freeze all choices and predict 1,024 unseen rows of fair input per seed.

- Fair AND, fair XOR and independent fair output bits are controls.
- For the switching task each result is XOR. Source bits are conditionally independent with
  probability 1/4 or 3/4 according to a hidden shared regime.
- Cross nominal mean run lengths 4, 16, 64, 128 rows with dense-regime shares 1/2 and 3/4.
  Within one duty and seed, reuse exactly the same training rows. Change their order only.
  For a nominal mean length L, base durations are L and L in the balanced case, L/2 and 3L/2
  in the uneven case. Jitter the durations within each regime in opposite pairs, then shuffle
  them independently. Use a random even displacement up to one third of the duration, with
  a minimum step of two for durations at least four. Keep a two-row run fixed.
  Rotate the 512-row schedule by an odd phase. All internal switches then avoid every fixed
  window edge below. Durations at the recording ends can be truncated.
- For each condition also shuffle the 512 input and result rows **together**. Use one common
  shuffled order per collection of rows per seed. All instantaneous associations and all pair
  training examples survive. This is a matched order control, not an independent replicate.

## Candidates and cost

Each receiver scores each sender separately. Shortlist eight, fit majority tables on all 28
unordered candidate pairs from the same 512 rows and use the lowest training error as in
ts-00029. Smaller anonymous indices win ties. Never optimize an edge, threshold or rule on
evaluation rows. All methods inspect 64 senders per receiver. Separate single-edge scoring
costs from pair counts.

1. Pooled absolute Pearson correlation.
2. Average absolute Pearson correlations in consecutive fixed windows of 8, 32 or 128 rows.
   A constant sequence gives zero. Width 32 is the preselected comparison. The others show
   sensitivity to scale.
3. **Primary** · One-step persistence. Record a bit indicating whether a sender and receiver
   agreed on this observation. Score how often that bit agrees with its previous value
   across 511 transitions. This streaming rule uses one previous bit and one count per edge.
   It requires no boundary. A slowly changing preference for agreement or disagreement
   can produce persistence even when the pooled correlation cancels.

## Gates

Before testing the switches, stop and investigate if the pooled or streaming score recovers
fewer than 60/64 pairs on fair AND or more than 8 on fair XOR in either seed, if any method
scores outside 48–52% on independent outputs, or if jointly shuffling rows changes any pooled
pair, fitted table or prediction score. Require identical held-out rows for all fits per seed.

For each seed separately count how many settings pass.

- **Balanced** · At least 48/64 exact pairs, 85% correct held-out bits and a gain of at least
  32 exact pairs over both pooled and its own shuffled counterpart.
- **Uneven** · At least 48/64 exact pairs, 85% correct held-out bits and within eight pairs of
  pooled or better. A net bias can make pooled scores informative here. Report shuffled scores
  alongside without requiring a gain.

Call the streaming method worth pursuing across the timing range only if it passes at least
three of four lengths in **each** duty on **both** seeds. Evaluate the same criterion separately
for fixed 32. Report the entire grid even on failure. A good result in only a narrow timing
range motivates further analysis, not tuning on these held-out rows.
