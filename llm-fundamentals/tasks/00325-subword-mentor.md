# F337 · Does the representation being predicted matter?

[F327](../00327-subword-sibling/README.md) recognized a missing neighbor
39.49% of the time among eight candidates but matched related words at
chance. Its moving teacher describes the text well enough to reconstruct
it. [F331](../00331-subword-neighborhood/README.md) found that a different
encoder, trained on adjacency, groups related words across unfamiliar
stories. Change what the predictor is asked to predict. Test whether the
new target makes cross-word search and reproduction compatible.

## Frozen target

Repeat the F327 schedule and F314 Eight initialization on the 3090.
Use the same live model, directional predictor, 128-coordinate key, 8,192
updates, learning rates, mixed precision and paired clean and altered
batches. Keep F327's moving teacher calculations as a reference. In the
branch loss, substitute frozen [F326](../00326-subword-lexicon/README.md)
Adjacent scores before top-16 selection. This teacher averages subword
embeddings without order, then projects. Compute only on clean 16-ID spans.
Use the same per-batch standardization, unit normalization and one minus
cosine. No category label, marker position or target reaches the live
encoder. Count the earlier teacher training on F299 separately.

* **Displaced** predicts the opposite sibling of another record using
  the same whole-record shift as F327.
* **Neighbor** predicts the actual opposite sibling.
* **Visible** predicts the scores for its own input. This measures how
  much direct imitation could transfer with the same branches and budgets.
  A gain here alone cannot be credited to masked prediction.

Compare against F327's Copy and Sibling from their actual weights.
Use a fixed FP32 target projection outside autocast. Check CPU-to-GPU
agreement on the first 4,096 training spans and the F326 intact panel.
Require absolute errors below 0.001 per score and at least 99.9% overlap
of selected top-16 memberships with the original reference. A near tie
can change the last ID. Keep the raw scores.

## Readout and gates

Use F327's visible key and joint read on F313 and F328. Match across
different words and repeat with a neutral noun. Also score the 372-way
F328 neighborhood descriptively. Use whole galleries within orientation.
Score 2,048 fresh and earlier 64-ID root reads with paired whole-passage
intervals. For teacher forecasts group consecutive sets of eight records
in each position as F327. Always compare the prediction with the actual
sibling, even for Visible. Use 5,000 resamples with identical indices
within each task. No closed exam or new supervision.

Neighbor is primary. On both galleries require 25% intact and 20%
with exact return, positive paired lower 95% bounds over Displaced and
Copy on both measures and over its own neutral edit on intact. Require
both directions and six groups over 12.50%, no identical key above 5%,
85% fresh exact roots and a loss of at most five points against Copy.
Also require a positive paired lower bound against F327 Sibling on
intact retrieval on both galleries. A point miss is negative, an
interval miss alone inconclusive. Check Visible separately. Require a
positive lower bound versus Displaced for an improvement on the local
forecast. This last diagnostic tests predictability separately from transfer.

Require F327 replay, input hashes and exclusions, exact stream and
schedule. Match F327's initial, Copy and Sibling messages and optimizer
checks. Change one target and verify other scores before standardization
are independent. Test alignment with synthetic IDs, a displaced failure
and known retrieval layouts. Verify nonzero gradients and clean optimizer
state. Stop at 4,096 when both 2,048 and 4,096 validation have under 90%
correct IDs. An early stop fails the joint test. Stop on a nonfinite
result, prerequisite failure, inconsistent replay or 90 minutes in a
stage. Recreate outputs from saved weights and recount on CPU.
