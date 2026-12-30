# F264 · At what rate can two discrete slots recover eight subwords?

Use eight **subwords** per input. The strongest [F262](../00262-subword-bits/README.md)
flat-table remedy kept a useful channel, yet it still lost many details.
Increase the bits per message without increasing the total number of
trainable parameters, output slots, reader steps or decoder width.
This changes the structure of the dictionary and the rate together.
Do not interpret the difference as a pure effect of bits.

## Matched rate experiment

Repeat Spread with one, two and four groups per slot. Split the
256 components of the query and each 4,096-row code vector into G
equal chunks. Normalize chunks, select the best row for each
chunk by cosine, and concatenate the selected parts divided by
sqrt(G). Pass the decoder gradient to selected rows and straight
through to the original unit request. The penalty is the mean
divergence of batch-average soft choices from the uniform alphabet,
averaged across slots and groups, weight 0.1. Scale cosine by
32/sqrt(G) so an isotropic query has similar score variance.
At G=1 use the exact F262 computation. All variants have the same
1,048,576 code parameters. Store first-slot and second-slot IDs
together per group as in F259. The pairs require 3, 6 or 12 bytes
for eight IDs (16 bytes as saved, 14 if each used 14 bits).
Compare sequential access and nominal payloads only. No claim
of elapsed time savings or net compression over an entropy coder.

Train from F259 initialization 2591 on the 3090. All arms start
from the same parameters and text, with the same AdamW settings
and loss. Batch 256, warmup 400, 40,000 updates with the cosine
stretched over that interval. Record validation at 0, 500, 2k,
5k, 10k, 20k, 30k and 40k. Stop as in F259 at 5k for collapse
and at 10k if both 5k and 10k validation accuracy gains over the
replaced message are below ten points. Keep the last step. Verify
that setup uses F262 Spread and reproduce its archived report
decodes on 256 rows at the same 24-bit rate before training.

## Tests and decision

Score the same 16,384 F259 report spans after isolated decoding.
Use clean, replaced pair, replaced first, replaced second and
slot exchange. Measure accuracy, bits, exact spans, group usage,
entropy, collision ceiling, total parameters and elapsed time.
Probe role geometry and free event recovery as secondary outcomes
under [F260](../00260-subword-events/README.md) on the same frozen
states. Query similarity uses the two concatenated selected vectors.
Only a rate that recovers at least 90% of report tokens and at
least 50% of whole spans, loses at least ten points to shuffled
messages and two to either individual slot replacement, and has no
more than 5% on a single message passes. Report the lowest passing
rate, or report negative if none passes.

Check all 4,096 group IDs, both position orders, bit packing and
code lookup. Confirm that no float crosses the discrete boundary,
that overwriting text cannot affect the decode of a saved message,
and that all code chunks receive gradients. Require a positive
and zero rate check. Rerun the F260 controls. Reproduce effects
and payloads after fresh weight reload, identical choices, bits
within 1e−5 and independent CPU audit of sampling, counts and the
decision. Stop on nonfinite outcomes, setup or replay failure or
a command over 75 minutes. Same open data as F262, no new seed.
