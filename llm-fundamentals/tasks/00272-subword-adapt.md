# F284 · What does learning to search do to the tree?

[F276](../00276-subword-open/README.md) found the text readable but its
neighbors weak. [F283](../00283-subword-bridge/README.md) learns a search
projection from the stored F263 root. Allow gradients into the writer
too. Does useful geometry emerge, and can the tree still unpack the
original details? The two outcomes can differ. The closed exam stays
sealed.

## Comparison

Keep F283's exact F281 inputs, Next, Synopsis and Shift pairings,
initial F263 Mean and projection weights, 8,192-step schedule and
0.10 symmetric contrast. For each fit train a separate copy. The
reader and writer share their original Transformer, so changes to
the writer also change how stored messages are read. No detail or
child loss in this experiment. The expansion and word-position
queries receive no training gradient. No hero ID, source row index,
labels, earlier predictions or candidate texts enter the message
writer. The test gallery stays outside fitting.

Train the projection in FP32 with the same AdamW as F283, learning
rate 0.001. Give the original tree its own AdamW with the same betas,
epsilon and decay, warming from zero to 0.00005 over 256 updates,
then cosine to 0.000005. Clip the two gradient norms separately at
one so the projection still receives its original first update.
Use the 4090 and BF16 Flash attention inside the tree. Keep all
messages at two 256-wide FP16 slots. A step covers 256 pairs, with
a 256 by 256 score matrix including one matching pair per row.
Record the first-step change relative to the F283 initial map and
verify correspondence with a frozen writer. Test the batched writer
against serialized F276 packets before fitting. Reproduce F283's
calibration, deterministic order and primary decisions.

## Readout

At steps 0, 256, 1,024, 2,048, 4,096 and 8,192 measure acquisition
on both F281 reserved views and token retention on F263 validation
blocks. Use the terminal weights, with no checkpoint selection.
Keep the F283 transfer test, all 128 hard and 512 random F278
episodes, centering and 5,000 paired episode resamples. Compute
and save the projected keys and unprojected roots for each length
and compare both. Include the F278 trigram and F276 contextual
mean comparisons. Show near-constant keys and dominant-packet rates.
Report Next and Shift even on failure. A high F281 score could come
from lexical overlap. Only the supplied synopsis explicitly teaches
the matching relation.

Separately, on F263's 2,048 open report blocks, test the original
and terminal tree as writers and readers in all four combinations.
Reconstruct from the serialized root alone. Test a full packet
substitution and measure whole-block and eight-ID exactness and
accuracy by position. Report the joint correct choice and intact
target in the F278 search by **reading the actual selected detail**
with the new shared decoder. A separate frozen F263 archive is
another way to preserve detail. It costs another model. A cached
projected key adds 1,024 bytes to a 1,024-byte root.

## Decision

The primary Synopsis key must exceed 60% on the two-way hard rival
test with both directions above chance and positive paired 95%
lower bounds over F283 Synopsis, Shift and character trigrams.
Require key variance at least 0.001 and largest duplicate share
at most 5% on both hard fields. For a separate claim that existing
skills survived require both newly written and old F263 roots to
retain at least 95% token accuracy with the new reader and at least
30 points over donor. Overall success requires both. Compare Next
to trigrams and F283 Next separately. Benefits over a fixed archive
cannot certify general understanding or unsupervised emergence.

Use source and packet checks, isolation, known and damaged choices,
full old-reader replay, gradient and optimizer tests. Save terminal
weights, train logs, messages, decoder outputs, decisions and checks.
Verify all held messages and readouts from scratch and independently
recount matching, donor controls, retention and decisions on CPU.
Stop for a mismatch, nonfinite value or a command over 100 minutes.
