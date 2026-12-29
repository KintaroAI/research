# F198 · Can one learned root retain eight ordered messages?

**29 December 2026** · [F190](../00190-latent-message/README.md) · [F191](../00191-latent-recipient/README.md) · [Hypothesis](../../LEARNED_SUMMARIES.md)

Test two-level memory of completed intervals. Encode 64 consecutive
contextual states to eight messages and then to one width-256 root.
Decode one root back to eight messages and each message to eight
states. The source reader's two upper attention layers see the
reconstructions. Test next-byte prediction only at the end of each
completed 64-byte interval. Earlier states can include information
from their own interval and cannot be used for earlier forecasts.

## Implementation and controls

Freeze F157 Dense 1461, the F190 Ordered encoder and decoder and
F191's independent Ordered recipient. Normalize source states using
the existing F190 parameters. Concatenate eight consecutive F190
messages in time order. Fit a second codec with F190's architecture
using the coordinate mean and scalar centered RMS of these messages
computed only on training rows. Train on child-message MSE. Keep
normalization outside the root. Never pass uncompressed states or
the eight child messages to either decoder for the learned routes.
Save the actual FP32 roots for every report interval and re-read
them before decoding. Charge bytes for model parameters, normalization
and payloads. Record training time. A root is 1,024 bytes per 64
original text bytes. History in earlier layers and the expanded
upper attention are still dense. This does not establish a speedup.

* Native queries the frozen upper layers using the original states.
* Children keeps eight first-level messages with no second compression.
* Mean learns a decoder on the mean of the eight normalized messages.
* Set adds a Transformer encoder block before pooling. The underlying
  messages may themselves carry temporal information.
* Ordered adds learned positions at the second stage with all shared
  parameters initialized identically.
* Reassign roots between passages at matched positions and reverse
  child order before encoding as sensitivity tests. Reassignment
  changes all decoded children and leaves original labels fixed.
  Reversal permutes already contextualized messages. Check effects
  on hidden-state recovery with both interventions.

Use one seed per codec and the F190 optimizer schedule. Each fit uses
4,000 updates of 128 groups, BF16 autocast, AdamW at 0.0008 peak
with 100 warmup steps and cosine to a tenth, and gradient clipping at one.
Keep the final checkpoint and record validation losses at initialization,
500, 1,000, 2,000 and 4,000 steps. Use identical batch order and common
decoder initialization. Train on F146 rows 384–511, validate on rows
18–21, report on 32 rows 384–415 of the separate report stream.
Each row is 8,192 bytes at a fresh context. No synthetic training on the six
F194 phrases, no word edit inference, no closed exam.

## Admission and decision

The comparison only addresses natural text. Require the earlier
Children route to recover at least 95% of bytes in **every** child
position and keep at least 75% of native next-byte choices on
validation. Verify all input and checkpoint hashes. Require at least
ten points less recovery when reassigning child messages, check
matching starts, actual optimizer updates and isolation of examples,
ensure split logits match the original model at boundaries, check
future edits and independently cross-check loss. Stop on failed
admission, nonfinite states or eight minutes per command. Requalify
Children on report data before drawing conclusions.

Primary test on all 4,096 report groups. Require Ordered to reduce
raw-state MSE by at least 10% against **both** Mean and Set and
to worsen its own MSE by at least 10% when children are reversed.
Require at least five percentage points more byte accuracy through
the frozen F191 recipient than either other root, at least ten points
lost when exchanging roots, and lower boundary loss than Mean and Set.
A state-only pass is inconclusive for downstream use. A weak reference
also makes the result inconclusive. A missed state test is negative.
Report exact child and 64-byte recovery as well as mean byte accuracy.
Tabulate native-relative loss and loss relative to one level. Gains
over equal-size alternatives need not make the root sufficient to
substitute for full history. Re-read recent states exactly in a later
test to isolate historical attention from the current query.
