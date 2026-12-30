# F335 · Can the tree correct errors as they accumulate?

[F324](../00324-subword-deepcopy/README.md) compared two training
streams for a five-merge subword tree. Its decoder practices matching
true children at each step. When it guesses a child and expands that
guess a second time, only the final text loss tells it whether that
longer route worked. Can matching those intermediate predictions to
their true packets improve 256-subword readback at fixed storage?

## One change

Use the F324 continuation with better clean 256-ID token accuracy,
Plain on a tie. Require its completed, verified, same-device record,
training stream, initial parameters and sampled updates. The choice is
adaptive on the open panel. It limits the result to that continuation.
Do not add a new seed, a new reader or wider packets.

Write the entire tree once. From each starting depth 1 through 5 descend
freely to the leaves. Keep the same six sampled text losses and their
mean. The previous auxiliary penalty was 0.5 times the mean of the five
direct child errors. Use 0.25 times that mean plus 0.25 times the mean
of the ten longer paths. Each term is the mean over positions and slots
of one minus cosine with the detached packet written for that same span.
For example, expanding from 256 to 32 takes three steps. Compare the
result with the original 32-ID packets, preserving order. No original
child enters the expansion or the test reader. This keeps total auxiliary
weight constant, though gradient norms and relative edge weights can
change.

Start again from [F314 Eight](../00314-subword-dose/README.md) with the
two copied depth rows. Follow [F324's plan](00312-subword-deepcopy.md)
for updates, rate schedule, optimizer, clipping, precision and panels.
Both use 60,000 updates on the same 480,000 ordered passages. Record
losses, timings and every validation endpoint. Keep the same early
stops at 10k and 30k, a 4,200-second training cap and immediate exit
for nonfinite values. A stopped or unmatched comparison is inconclusive.

## Qualify the new loss

* Rerun F324's source, archived-reader, wire, donor, subtree and
  gradient checks on the same device. Require the saved F324 reference
  predictions and packets to reproduce.
* Check the frozen six text losses and all fifteen target alignments
  against separate descents on the actual training batch. Use F279's
  full-precision tolerance of 0.0002 absolute, 0.0001 relative.
  Preserve the shorter-depth row subsets. Verify that the old objective
  is recovered by assigning zero share to the new terms.
* Exercise a detached target and swap its sibling. Require distinct
  loss for mismatched ordered targets, zero target gradient and nonzero
  finite gradients on both the prediction path and the writer.
* Recheck graph capture, reset optimizer moments and zero and positive
  rate updates. Stop on any failure. Keep the closed exam sealed.

## Decision

Use the same 512 clean passages, stride 3,072 on F257's open report.
One message holds two FP16 vectors at 1,024 bytes. Save just one root,
generate the descendants, and require a gain of at least **two points**
in correct subwords over the matched F324 read with a positive lower
95% bound, 95% correct at 64 and a 30-point advantage over unrelated
packets at all six levels. Keep the F279 90% root criterion separate.
Recompute paired intervals with 5,000 bootstrap samples of 512 whole
passages, seed 2791. These describe passage uncertainty for one fit.

For the same passages measure **whole** 256-ID reads from two saved
128-ID packets (2,048 bytes) or four saved 64-ID packets (4,096 bytes).
Count all 256 positions together. Report exact shorter spans, common
and remaining subwords, child alignment and order after each expansion.
Separate text recovery from improvements on the auxiliary target.
Repeat inference from saved weights in a fresh process. Require packet
and choice equality, an independent bits reduction within 1e-5,
validation endpoints, plus a CPU recount of the schedule, empirical
counts, controls, paired intervals and decision.
