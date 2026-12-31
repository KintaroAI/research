# F465 · Learn when to permit a strong memory correction

[F462](../00462-recsa-limit/README.md) found that a global
.04-bit risk budget improved the top ten but yielded no extra
first-choice names. Let a small gate learn from examples when the
recent reader needs more help. Freeze the reader and locator.
Test F459 and F462 unchanged at every ordinary position as well
as the known two-name questions.

## New training controls

Use the same F446 training data generator, without its weights.
In the existing training order take the first 4,096 interrupted
examples with the answer after at least 1,024 visible IDs and
the earlier mention at least 512 positions before the final
query. Require the answer itself to belong to F441's eligible
set. Include all their intact twins. Also take 4,096 unedited
training contexts, one from each consecutive 4,097-ID window
starting at training position 305,000,000. Use the first eligible
target after 2,048 IDs in each such block, skipping blocks lacking
one. No further exclusions. The inputs are open training text,
before any use of development scores. Record any exact 64-token
training prefix overlap with a scored development context.
Do not admit if one occurs.

Build F452's Recent and Copy inputs and Relative weight for
each, using F441's masked locator. Compute both forecasts
before looking at the next ID. Run the gate on every evaluation
position, irrespective of target. Training uses only eligible
targets since no other probability can change.

## A reader with a veto

The gate receives only properties of the two forecasts and
the relative trust weight. No word identities, passage positions,
source availability, split lengths, name alternatives or correct
answers. For each conditional name distribution use its top mass,
margin over second, normalized entropy, squared mass sum and the
log total eligible mass from the whole forecast. Also use the
probabilities assigned to the other distribution's favorite,
the overlap of the two conditional distributions, their total
variation, whether the two favorites agree, and w.

Using standardized features from this same training sample, fit a
single hidden layer with 32 tanh units and one sigmoid output u.
Initialize with PyTorch seed 4651. Set the final bias to −2.
Take the action of the .04-bit budget with weight (1 − u) and
unbounded Typed with weight u. Predict by the resulting mixture.
For this experiment the .04 guarantee is relinquished. Report
the number of large errors. Optimize log loss directly with
full-batch AdamW for 1,000 steps on CPU at .01, weight decay .01,
FP64. Hold training features and initialization fixed. Give the
interrupted examples 10% of the objective, the intact and
ordinary blocks 45% each. As predeclared diagnostics change only
the interruption prior to 1% and 50% and split the remainder
equally. Compare against the .04 and Typed endpoints. Rotate
gate outputs by half of each panel as a control preserving
the distribution of permissions within it. Keep story pairs
together. Apply the permission to the actual local w in every case.

## Decision

The primary 10% prior must satisfy **both** F462 criteria.
Keep at least 90% of the better paired counts for each placement,
at both lengths. Hold the upper 95% bounds on added loss to
.002 overall, .05 on eligible words, .05 on 4K intact names.
Save at least .25 bits on interrupted 4K names with a positive
lower bound and gain 20 first-choice answers on the 768 4K
interrupted edits, again with a positive lower bound. Count full
top tens too. Score first versus Recent, retaining the F462
paired definitions, grouping and 5,000-draw seeds. A separate
test of learned preferences needs at least .005 fewer bits on
eligible ordinary words than rotating the gate outputs, with
a positive paired lower bound. Negative for a point miss and
inconclusive for insufficient interval precision. Evaluate each
variant separately. These overlapping panels are development
evidence only. A positive result needs a disjoint follow-up.

Require F462 replay, correct subsets, paired order and forecast
alignment, normalized mixtures, finite optimization, no future
information and independent CPU recalculation of training inputs
and outcomes. Check model and optimizer controls, including
constant features and rotated gates. Abort if any prerequisite
fails. Save the trained gate, aligned features, costs and forecast
evidence and verify in a fresh process on the same device.
