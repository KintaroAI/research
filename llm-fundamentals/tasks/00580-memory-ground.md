# F592 · Ground each memory separately before composition

## Decision

Can the frozen reader use the contents of a root if the adapter learns
the four parts of the two relations, without any answer training?
F590 reached 87/128 complete scenes on compact color-value lists.
F591 uses only answer supervision. At its 512 checkpoint the joint
pilot was at chance despite lower loss. Separate grounding from
composition by supervising the messages before the reasoning task.

Keep the F590 inverse text, supplied independent records and queries,
F314 natural fill, two FP16 vectors per record, F591 training scenes
and its MLP shape (one shared 512-hidden-layer network with four
2,048-wide outputs per root). Freeze Qwen, F314 and all lexical
embeddings. No original record text, decoder, question, actor choices
or other record enters the adapter. During training only, render
each event as the two corresponding color-value pairs in the original
clause order. Supervise the adapter by squared error to the four
content token embeddings of the compact form divided by the common
embedding RMS. No classification, no vocabulary lookup on predicted
vectors, no textual intermediate answer. Punctuation from a constant
template separates the four slots. Charge these four extra positions
per record against the shorter interface. This deliberately teaches
a compact lexical representation. Do not call it emergent language.

Use seed 591, identical initialization to F591. Scale each output to
the global embedding RMS during training. AdamW .0003 with clipping 1,
128 independent sampled event occurrences per step for 4,096 updates.
Use all training scene variants of both relations. Measure held-out
pilot slot cosine and exact nearest candidate rate at 0, 128, 512,
1,024, 2,048 and 4,096. No early model selection. Stop on nonfinite
values or if fewer than 50% of content targets are identified at
both 1,024 and 2,048 using the task vocabulary. The threshold is
lenient against random guessing among eight colors or 16 words.

## Setup

Require each F314 record type 99% exact on 62 pilot strings.
Content embeddings with the constant delimiters must match the
entire F590 compact list prompt byte-for-byte at the embedding
interface on all pilot rows. Require 85% correct and 50% whole
groups on compact pilot text or qualify the main reference from
its F590 verified controls plus bit-exact pilot interface. An
independent permutation of either input must leave the other
unchanged. Oracle and corrupted score fixtures must give their
known counts. A rehearsal update must change only the adapter.
Verify shapes, finite gradients and full train/test pair separation.
Use the 4090 for Qwen, with the topic venv.

## Test and decision

Use the same 128 open test scenes as F591. Compare continuous content
with punctuation (primary), the identical vectors with punctuation
removed (keep newline separators), a nearest candidate control
(snap every slot independently to the closest role embedding by
cosine and restore the punctuation), and compact text. The snapped
diagnostic has a known alphabet and slot types. Report nearest-slot
accuracy and whether the sentence alone supports the correct two
bindings. Erase or swap A or B as in F591 and audit all changes.
Keep both clause orders and show unrestricted first-token scores.
Decision as in F591. Require 70% rows, at least 44 perfect scenes,
at least 13 in opposite order and a positive lower paired difference
versus both information erasures. An interval-only miss is
inconclusive. Report the paired difference against compact with a
scene bootstrap. Count content, control tokens and bytes separately.
This tests a supervised interface. It cannot show the writer invented
a semantic code or that the reader can reason recursively in it.

## Exploratory checks for emergence

Use the frozen writer alone, then the continuous mapped content.
For each held-out event retrieve the equivalent event against a
role-swapped alternative using flattened cosine. Try both paraphrasing
into the direct wording and simply reversing the clause order.
Also use an unordered bag of word IDs as a tie control. Report ties
and correct matches, by role. Do not let the trial question reach
this comparison. Inspect this geometry separately from answer
quality. Require success independent of clause order for any
stronger claim. Hold the closed exam sealed.
