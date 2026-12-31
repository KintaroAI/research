# F591 · Can a question-blind adapter make two F314 records usable?

Build on the admitted F590 text reader. Use F314 Eight with the F257
tokenizer, two independent events of at most 16 IDs each. Fill unused
positions with period IDs. Each message is two 256-wide FP16 vectors.
Check published hashes and positions. Freeze both models. Supply the two
addresses. Neither encoder nor adapter may see other records, questions,
actor options, indices, order of the sample, or any answer key. The reader
receives the same question as in F590. No memory text or cached states
from the task may bypass the summaries. Test each wording only if it
clears F590. Check exact records via the archived decoder on every
pilot and reporting message. Require at least 99% exact task tokens
per role and eligible wording on pilots, report misses on test. Do not
exclude failed test decodes. Inspect and requalify on setup failure.

Compare the adapters and the F590 controls on identical groups. Fit on
disjoint pairings, hold out both object and person pair in test. Check
first trainable gradient and first update, frozen models and identity of
repeated messages before the main run. Measure direct answer changes,
joint eight-answer wins, cost, memory positions, bytes, time per fit and
per query. The two texts must never be joined inside a writer.
Register exact fit, readout, decision thresholds and setup checks in this
file before implementation of training or access to test scores.

## Filler correction before pilot

The repeated period check lost a name and final punctuation in the
ownership fixtures, with two of the four non-padding strings exact.
Before seeing any F590 result, switch to the leading IDs of the fixed
string " It was fun." for the remaining zero to four positions. The
four miniature fixtures were exact with this suffix. Keep period as a
negative comparison. Recheck on the full 32 F590 pilot scenes in
both directions. If merged roots still fail 99% exact records in a
required cell, diagnose the loss with the original two unmerged leaves
and use them only after a separate successful qualification. No lowering
of thresholds or selection of individual rows.

## Fit and scoring locked after the F590 text test

Only inverse wording qualifies (961/1,024, 88/128 whole scenes).
Use two four-vector soft prefixes, one per record, in the same chat
template as F590 with the suffix question unchanged. A shared MLP
sees one flattened root at a time. Normalize and expand 512 input
coordinates to four Qwen embeddings via 512 hidden units. No embedding
lookup by the adapter, no text expansion, no original memory cache,
no learned per-scene ID. One initialization and 4,096 training
scenes with disjoint object and person pairs. Use BF16 Qwen, FP32
adapter, AdamW at .0003 with clip 1. Identical seed 591 and sampled
rows for both fits. 1,536 updates each, 32 rows each. Compare:

* Single. Alternate the question (which color contains this item,
who has this color) on each record alone. No joint answer training.
* Joint. Train directly on who has this item using both messages.

Use full-vocabulary answer cross entropy on the first token. In
Single only the question suffix and target depend on which relation
is asked. Use the actual corresponding color as the query for the
second independent task. These are supervised component probes.
Joint is primary. Hardware differs (4090 Joint, 3090 Single), so
compare quality rather than training speed. Check pilot progress
at 0, 128, 512, 1,024 and 1,536. Stop on nonfinite values or the
campaign deadline. Early futility at 1,024 if both trained-answer
and joint pilot accuracies are below 55% at both 512 and 1,024.
Evaluate terminal checkpoints once on the test panel, independently
replay predictions and CPU audit. Include A or B held constant within
scene and swap the A or B assignment counterfactually.

Check correct Qwen token/embedding alignment and original F590 panel,
each role's exact recovery on unique pilot records, repeated-independent
message consistency, known positives and damaged metric fixtures.
Rehearse a disposable update in each arm, require a finite nonzero
gradient and a parameter change only in the adapter. Both arms must
start identically. Check the second GPU on the same model with the same
fixtures. Report one-hop accuracy including unrestricted first token.

Signal of composition requires >=70% paired rows (20 points over
either erased ceiling), at least half of inverse English's complete
wins overall (44/128) and on opposite order (13/62), and a positive
lower 95% paired scene gain vs either erasure. A point miss is
negative. Crossing the confidence threshold only is inconclusive.
These pilot floors ask if the method retains a substantial fraction
of F590. Report both answer margins and unrestricted hits. One tested
seed and supplied memories cannot establish general reasoning.
