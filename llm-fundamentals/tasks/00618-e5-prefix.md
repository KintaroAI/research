# F630 · Can an opaque four-slot prefix preserve a directed event?

[F627](../00627-e5-reader/README.md) transcribed all 384 held-out
event strings into eight Qwen positions, with the changing five
supervised directly by the true word embeddings. Test a more compact
code without word or answer targets. Keep the E5 encoder and Qwen
frozen. Use the previously qualified ownership task. No city queries.

## Intervention

Use each of the 2,688 F627 training events in exactly its old input
form, before any question. Run frozen Qwen on the chat start and
the eight event tokens. Take the final position (period plus newline)
after layers 12, 24 and 36. Cache those three contextual states in
float32. In this Qwen version 12 and 24 are residuals while 36 is
the final normalized output. Check this on the actual model.
The input punctuation token is constant across the dataset.

Group opposite orders of the same actors, verb and color. For each
layer, form the target center m = (a+b)/2 and direction d = (a−b)/2
in float32. Let V be the mean squared deviation of m from the
training mean and D the mean square of d, over pairs and coordinates.
Compute one V and D per layer on training only. This removes the
constant residual from the direction target.

A small 768→256→8192 GELU network reads one standardized E5 vector
using F627 train statistics and maps it to four unconstrained positions
of width 2048. Rescale each slot to the training word embedding RMS,
then use BF16 for the reader. No slot is assigned to a particular
word. The student input is the three chat prefix tokens, four learned
positions and the punctuation ID. Fit only the small projection.
Preserve gradients through Qwen without changing its parameters.
Only the last position supervises the student. Train on teacher
states before questions, role answers and incoming visits exist.
Never present two events in the same attention context.

## Matched loss and damage

Compute student center M and direction U on the same reversal pairs.
Average MSE(M,m)/V and MSE(U,d)/D equally across the two terms and
three layers. For the damaged control replace the direction term with
the mean of the errors against d and −d. For the intact arm compute
both terms against d. The damaged control sees the same set of target
states and inputs with both possible alignments, suppressing sensitivity
to order. It is not an unbiased regularizer. Also evaluate the common
untrained starting weights. At inference use one E5 vector alone.
Report norm, agreement, center and direction losses separately.

Same seed 630, same uncoupled example inputs, optimizer and training
batches for both arms. Each sample contains eight uniformly selected
name pair and color combinations with replacement, crossed with both
verbs and both orders. Batch 32, 1,024 updates, AdamW .0003, weight
decay .01, clip 1. Final step only. Preserve curves and both models.
Read every output with an unrestricted Qwen next-token decision,
including exact tie failures. Never add an answer vocabulary filter.

## Gates

Require exact archived order, split and template hashes. Reproduce
F627 text, empty and supervised controls on the same reader. Verify
teacher ID and embedding paths, layer identities and bitwise replay
on a full batch, no zero directional norm and finite nonzero V and D.
Check stable direction by comparing every color difference d to the
mean of the other seven colors for the same name pair and verb.
Require positive dot product for at least 90% of 672 comparisons at
each layer for each verb. Verify that the direction loss, before
combining with the center loss, is 0 for a perfect match, 4 for
reversal, 1 for zero differences. Verify sign invariance for damage.

In a disposable train-only test on the first eight distinct
pair-color combinations from different name pairs, cross both verbs
and both orders. Use 64 updates with the same intact optimizer. Check
nonzero finite gradients and unchanged frozen weights. Require lower
total loss and positive student-to-teacher directional dot products
(average dot divided by D per coordinate across the three layers)
for at least six of eight pairs per verb. Discard the probe state
and reinitialize before both real fits. Block on a failed check.

## Decision

Use F627's 1,024 owner questions, 128 panels and 24 held-out pairs.
Test each checkpoint on the actual record, a reversed record,
a fixed actor order and a disjoint pair. Count complete eight-way
panels, repeated and distinct examples, and all role by verb cells.
Measure which role switches are lost. Require 70% rows, retaining at
least half of the original completely solved panels and positive
lower 95% paired bounds over the intact model's fixed-order and
unrelated controls and the fully trained damaged model. Resample
unordered name pairs 20,000 times, seed 630. Report gains and losses
against the F627 transcription. Keep state matching separate from
downstream accuracy. Include costs for teacher calls, fitting, prompt
length and stored vectors. Verify scores after a fresh reload. One
RTX 3090. One hour cap, no closed exam. Failure to meet a quality
threshold does not establish that all compact codes fail.

## Separation of data and scoring

Fit in an isolated process on the training matrix, its standardized
inputs and layer-state targets only. Include a same-width, untrained
projection as a negative reference. Resolve each of the 384 test
records once with that projection, independently of pairing. Use the
original event question suffix and the unchanged frozen reader.
Response reuse by exact row permutation is allowed only after
checking equality of all prompt pieces. As a secondary diagnostic
on the untrained and both terminal adapters, measure teacher-state
loss, directional sign and nearest training vocabulary cosine. A
useful prefix may depend on Qwen's internal attention even if it
cannot be decoded by isolated token similarity.

The frozen E5 representation and location are unchanged. It is
the input to Qwen that shrinks. Count four × 2,048 BF16 values
if the intermediate prefix is stored, and report the constant
punctuation separately. Do not claim permanent storage savings.
