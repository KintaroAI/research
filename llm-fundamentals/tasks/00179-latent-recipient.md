# F191 · Can an independent recipient read a stored message?

**29 December 2026** · [F190](../00190-latent-message/README.md) · [Memory as a language](../../LEARNED_SUMMARIES.md)

Freeze everything from F190. The original reader and compressor were
never trained to send symbols to this recipient. Give each new
recipient only the width-256 vector summarizing a completed group of
eight layer-two text states. Train it to recover all eight original
input bytes simultaneously. Exclude teacher forcing, the old decoder,
external text, residual states and the next group. This measures
a new supervised decoder’s ability to learn a message. Whether
a language emerges spontaneously remains open.

## Controls

Use three identical fresh Transformer decoders and a new byte
projection, one fit for each of Mean, Set and Ordered. Check
identical initial parameters. Keep encoder, source, recipient
training stream, batch order and budget fixed. Use an independent
seed for initialization. Train each for 3000 updates, batch 128,
cross entropy over 256 unrestricted symbols at each of the eight
positions, AdamW, 100 updates warmup to 0.0008 then cosine to
a tenth. Clip at 1. Use deterministic BF16 mixed precision, FP32
evaluation and a 4090. Measure validation at the beginning, 500,
1500 and 3000. Use the final checkpoint.

Use F146 training rows 128–255 in 8192-byte units, disjoint from
the F190 codec rows. Reserve validation row 1, then 16 report rows
336–351. Mark a report group unseen if its exact eight bytes never
occur at **any** byte offset anywhere in the combined 2 MiB of
codec and recipient training material. The original F157 source
may have seen these strings elsewhere. Check disjoint streams,
unseen group count, F190 recovery scores on saved fixtures,
decoder separation, group permutation, sensitivity, real optimizer
updates and an independent raw byte comparison. Stop at failed
admission, nonfinite outputs or 10 minutes compute. No closed exam.

Report byte accuracy, all eight right together, errors by slot,
and accuracy after replacing the message with that of a different
group. Also reverse the eight input states inside the frozen
compressor. Check whether the recipient then follows their reversed
order. The states themselves keep their original contextual history.
Publish examples chosen by fixed row order. Distinguish seen and
unseen groups. For the Ordered code to qualify require 75% correct
bytes on unseen groups, 20 percentage points over both controls,
10% exact unseen groups and at least 30 points lost under message
substitution. If byte accuracy passes but exact groups do not, call
it inconclusive. One start, one recipient family. This cannot
establish semantic communication or memory stability after drift.
