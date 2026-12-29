# 00106 · Will competing with every route repair a hidden visual address error?

**29 December 2026** · [C115](../00115-all-endpoints/README.md) · [Admission rules](00106-all-endpoints.json)

[C114](../00114-cue-endpoints/README.md) selected the correct unordered
side pair in every held case with a restricted candidate list. When all
routes could win, start 11402 lost 25 points on sides. It ignored the
difference between the two diagonal requests and recognized only half
the individual symbols. Keep the same side supervision and ask whether
offering every candidate at training can expose those errors. Choose a
selector for reuse only after the address and exchange tests.

## One change to the training likelihood

Use C114's exact images, cue tiles, symbol keys and starting weights for
both 11401 and 11402. Pin its archives and both pairs of frozen C113
backbones in the spec. The 474-parameter selector still scores each tile
separately, then adds one score from each for an ordered pair of distinct
addresses. Train with negative log likelihood of the requested XOR.
The marginal probability is a softmax over allowed ordered routes
weighting the frozen receiver's predictions for those routes.

- **Mask** includes C114's eight ordered sides. Reproduce C114's scripted
  comparison while also computing and discarding two diagonal outputs.
- **All** includes all 12 ordered candidates. Both arms compute the same
  six frozen predictions per board, including diagonals. There are still
  only eight side requests and eight corresponding answer bits per board.
  No diagonal requests, diagonal target bits or address labels enter
  optimization. The predicted diagonal outcomes are available to All.
  A successful comparison would concern transfer of requests, with
  familiar candidate evaluations.

Keep the frozen C113 Contrast sender and reader for the primary comparison
and C113 Linear with its own receiver for the control. Apply 512 Adam
updates at 0.005, four new scenes per update. Each scene repeats its four
cue tiles and 16 marker assignments. Score the highest permitted route
before each update. Save initial, 16, 64, 256 and 512 snapshots. Verify
the Mask snapshots, live mistakes and held scores against C114. Compare
the parameter arrays and errors exactly, and allow at most 0.000001
difference in a batch mean loss. Stop if the original arm fails to
reproduce. Charge for the extra candidate evaluations over C114.

## Setup before any fit

Repeat every C114 image and cue check with the same two pilots and all
four frozen networks. Verify the known route, ordered input groups,
invariant and changing answers, broken controls and the ability to decode
each single marker. Independently verify both frozen diagonal predictions
against the prescribed XOR, on the same plane and receiver used to
compute the training candidates. Recheck after any change to inputs,
weights, candidate processing, loss, routes, readout or scoring.

A bug could leave the diagonal scores outside the objective. On both
pilots and each frozen network, start at equal candidate scores, then
raise the NW–SE ordered candidate score by 12 for every side request.
Mask's loss must be unchanged. The mean loss with All must rise by at
least one nat for every requested side order. Half of each order's
targets disagree with that diagonal. Verify the base loss and gradients
for both rules using a separate calculation on the candidate values.
Require maximum absolute errors ≤0.00001 for mean loss and gradients
of the mean per-batch objective with respect to route scores.
Stop on any failed gate or undetected target access. Admit before fitting.

## Fixed test

Use unrestricted hard selection at every test checkpoint. Score after
training on C114's already inspected 120 held scenes and on 120 fresh
ones per start with the same odd placements balanced ten times per
marker and cue. The training images and tiles have even offset sums.
Use C114 marker and tile training seeds 21401/41401 and 21402/41402,
the original held seeds 31401/51401 and 31402/51402 and fresh held
seeds 71401/81401 and 71402/81402. All symbols recur. Only the paired
diagonal requests are held out of practice.

Retain the [C114 gates](00105-cue-endpoints.md#controls-setup-and-stop)
separately on each start, split and family at 512. Require ≥99% hard
answers and ordered routes, ≥95% in each 480-answer subgroup, ≥99%
standalone addresses, ≥96% whole images, perfect Oracle, a 20-point
advantage over both Fixed and the family-aware cue-blind ceiling,
48–52% after scrambling, and ≥98% response on changed targets. Record
wrong reversals of unchanged answers too. The decision additionally
requires All to gain at least 20 percentage points on both sides and
diagonals over Mask on 11402, losing at most one point on either
family on 11401. Both splits and both Contrast starts must pass. A split
across starts or evaluations is inconclusive. No recovery on either
11402 split is negative even if 11401 remains perfect. Report all
controls and any 11401 regression. No extra starts or tuning.

Use one comparison, the RTX 3090 only and 45 minutes after lab start.
Verify choices, decisions and counts independently from saved weights.
Stop on leakage, a failed reproduction or prerequisite, disagreement
on a winner or answer, a completed comparison or the deadline. Keep
the closed exam sealed.
