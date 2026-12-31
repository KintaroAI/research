# F594 · Can word selection learn roles from the reader alone?

## Why try it

F593 changed the connective words and lost the assignments despite
exact reconstruction. A new helper should be insensitive to shifts
in word position. Test whether questions about two events are enough
to induce a useful role split without training the helper to copy
specific labels. This is a new encoder and a controlled comparison
among its objectives. F592 is a historical reference.

## Boundary

Each record arrives separately, before any question. Split only
at periods and whitespace. Provide two learned attention queries
per sentence and the same MLP over frozen Qwen word embeddings for
both sentences and both records. No position, stop list, vocabulary
of roles, other event, choices, task ID or question enters the helper.
For each query, scores are shared word by word. Softmax over that
sentence. Each output is a continuous weighted average of frozen
lexical embeddings. Match the word boundary convention in the
compact prompt (initial position without a space, all subsequent
positions with a space). Average any split subwords for this
convention. A fixed colon and period separate each pair as in F592.
There are four content positions per record, eight including
punctuation. This is a strong structural prior, not free discovery
of an arbitrary format. An event still has exactly two clauses and
there are two relations. No text expansion or hard word selection
in the primary path. Charge the memory for storing those embeddings
as well as a possible discrete alternative.

## Objectives

Keep the same open F591 inverse training examples (4,096 scenes),
sampling and initialization seed 594 across three fits. Use one
hidden layer of width 128 with GELU producing two scores. Normalize
input magnitudes with per-word RMS. Match updates and rows, report
actual compute and teacher precomputation separately. AdamW .001,
gradient norm clip 1, 2,048 updates of 32. Frozen Qwen2.5-3B-Instruct
and its exact F590 tokenizer. Each optimizer trains only its scorer.

* Label uses the correct owner as the only supervised answer.
* Teacher is primary. Minimize cross entropy from the frozen reader's
  first-token distribution given **original inverse English**.
  Use top 32 logits renormalized at temperature one and a full
  student denominator. No gold answers or candidates in its loss.
  Record retained mass. Use the 4090 for this teacher and student.
* Lexical is a positive control. Target the four known word
  embeddings per record as in F592. No answer objective.

Same seed and sampled rows. Label on the 3090, Lexical on either.
Fit comparisons describe one start and hardware may affect training.
Use the 4090 for all test readouts. Check at 0, 64, 256, 512, 1,024
and 2,048. Stop a fit on nonfinite gradients or at 1,024 if both
512 and 1,024 stay under 55% on the paired pilot and less than
50% of the highest attention weights point to the intended words
in both records together. Check training costs and record scope on
a campaign timeout. No checkpoint choice by test performance.

## Qualification

On 32 disjoint pilot scenes pass oracle weights on the relevant
positions through the actual value and punctuation path. Require
exact equality with compact embeddings in every tested form
(original, changed verbs, direct sentence structure). Check this
can answer the primary questions with at least 85% accuracy and
50% perfect scenes. If an alternate grammar cannot capture the
relevant words, report that failure, fix the writer and requalify.
Hold out complete object pairs and person pairs as in F590. Check
separate messages against independent permutations and no explicit
scorer access to the grammar parser. Check known-good and corrupted
score fixtures including ties, teacher top-32 indices vs raw logits,
and one disposable update per arm, finite changes only in the scorer.
Never warm start from a pilot update.

## Evaluation and interpretation

Keep the eight F590 interventions and the 128 held-out scenes.
Use all three forms on the same original question and use the F593
reverse question on the original records. Fit only on the original
wording and the forward question. Use the actual soft messages,
then check an argmax version. Log independent attention maxima
per sentence, role and grammar and the full word distributions
on an example. Include erased-assignment controls on unseen verbs.
Use supplied records, no search or closed exam. Replay all endpoints
and audit the scores independently on CPU.

Require the primary Teacher arm to solve the original **and** unseen
verbs at the F591 floors (70% rows, 44 perfect scenes and 13
opposite-order scenes each, positive lower 95% paired gain over
each verb erasure). Require at least 90% of each intended role to
be the highest-weight word on both forms to call it spontaneous
role selection. A common reversal of the two slots is an alternate
organization, recorded separately. Report the same measures for
Label and Lexical. Separate ability to use a record from whether
it learned the expected convention. A missed point criterion fails
that claim, an interval-only miss is inconclusive.

As a new surface stress, test substituted verbs “sits in” and
“went to” on a separate seed 594 held-out panel if the compact
interface and English reader qualify (F590 criteria). Include the
question about the owner with the same interventions. Require a
separate 32-scene setup, report all 128 scenes. These are the
same word sets and pair partition. Do not infer novel entities
or general language transfer. Compare the F593 order-max and
elementwise product representation on the same two-choice address
challenge without any explicit search training.
