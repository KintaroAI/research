# F320 · Can one model read both old leaves and its own growing tree?

The [F314](../00314-subword-dose/README.md) Eight tree recovered
1,843 of 2,048 clean passages but read 36 of 7,808 markers from
old leaf messages. [F318](../00318-subword-align/README.md)
found that a conversion learned after training failed for F296
Uniform. Try [F289](../00289-subword-preserve/README.md)'s idea
during the initial transition from eight IDs to a recursive
reader. All tests are open. Keep the closed exam sealed.

## One extra reading per block

Repeat F314 Eight on the same 4090. The same 30,000 draws of 32
64-ID blocks start from F259 Mean, seed 2631, with eight random
positions per block replaced using the original F314 schedule.
Both source and target are the altered text. Hold a frozen F259
Mean copy on device. At each step it encodes the same altered text
into eight leaf messages using BF16 inference, with FP16 bytes at
the interface. No previous training examples are stored. Give those
leaves, without labels or source text, to the live tree's own shared
leaf decoder. Add exactly one quarter of their mean text cross-entropy
to the ordinary F314 objective. This gives an old read the same
coefficient as each of the four current text reads. No other
distillation loss. Do not feed the frozen writer at inference.

Keep the optimizer, step sizes, teacher-independent validation,
terminal reporting and 10k stop unchanged. This is a comparison at
equal training rows and updates. Extra inference and decoder work,
additional frozen weights during training, different loss scale and
gradient clipping are costs of the intervention.

## Decision

Require the unchanged F314 absolute screen for Dual. Independently
require all of these.

* At least 95% of all 7,808 previously saved natural leaf markers
  readable through the changed decoder.
* At least 99% of 5,239 natural primary markers readable through
  freshly written leaves.
* New 64-ID token accuracy within one percentage point of Eight
  or higher. Whole-passage recovery within five points or higher.

Also report F314's relative screen versus one substitution, Kate,
natural and synthetic vocabulary tests, costs, donor and slot changes,
and full passages. A single read of one target per old leaf tests a
specific compatibility failure. It does not certify all old text,
edits across versions, multiple updates of the archive, language
understanding or success at fewer bytes.

## Controls

Bind the six archives and require exact F314 Eight schedule, draws,
first batches, fresh model and optimizer, current and legacy baseline
marker transcript and original F259 packet digest. Verify no parameter
or buffer drift of the frozen writer. Check first loss components,
nonzero training signal into the current decoder, zero and positive
updates and changed outputs after replacing the old packets. Erase
input and re-read physical messages, check boundary cases, save
weights and step logs, repeat predictions exactly on the same card
and independently audit exposure and results on CPU. Stop for
failed prerequisites or verification, nonfinite outputs or any
command exceeding 55 minutes.
