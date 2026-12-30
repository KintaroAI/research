# F298 · Can the tree speak in discrete messages at every step?

[F280](../00280-subword-trits/README.md) used 96 bytes for the root
but intermediate messages occupied 1,024 bytes each. [F274](../00274-subword-protected/README.md)
used only 12 bytes per node throughout and could barely recover
text past a single merge. Test a middle case. Keep one hard format
at all heights while retaining the same root budget as F280.

## Change where we round

Use F280 Hybrid, one sign bit on the even coordinate and two bits
on the odd one, packed as 256 triples in 96 bytes. Only those bits
and a fixed decoder determine each transmitted value. Preserve
the ordered slots and the F280 identity surrogate gradient.

* **Root** is the archived F280 Hybrid model. Internal values are FP16.
* **Up** sends the hard packet after encoding each leaf and after
  every merge. The reader predicts FP16 children.
* **Both**, primary, also sends a hard packet after every expansion.
  A 64-ID path has four successive hard steps to write it and three
  more to read it. Already unpacked messages never get rounded again.

Start both new arms independently from [F263 Mean](../00263-subword-recursion/README.md),
using F280's 4090, optimizer, 40,000 updates with 32 blocks of 64,
schedule and input order. Optimize the same four text losses plus
half the one-step cosine loss, measured on actual transmitted child
values. Keep the final checkpoint. No per-edge dictionaries or new
parameters. Each node costs 96 bytes regardless of subtree height.
Storing all 15 messages per 64 IDs would cost 1,440 bytes, versus
112 bytes for the original 14-bit text. For root recovery discard
every intermediate message. Keep only the root. Distinguish traffic,
working space and persisted bytes.

## Screen and verify

On 2,048 open F263 report blocks measure token accuracy, surprisal,
exact spans, donor, slot replacements, distinct packets, entropy
and constant fields. For each height also decode the real message
at that height without replacing its predicted children by the
true ones. Measure exact child reproduction and bit differences
between original messages and those generated from the sole root.
Test the F280 model through its original path and also through both
new paths without retraining. Compare the two retrained arms to
their frozen-weight interventions. Keep the closed exam sealed.

Both passes if it restores at least 80% of subwords from the
64-ID message, exceeds the donor by at least 30 points,
has at most 5% largest-packet share at every written height,
and the paired 95% lower bound versus archived Root is above
−5 points. Use F270's 5,000 whole-row resamples. Report Up and the
difference from Both separately. An exact lower-level packet
requires every bit. Only claim lossless expansion on exact recovery.

Gate on initial replay of F280, source and schedule hashes, physical
packet encoding versus an independent CPU implementation, isolation
after erasure, order, boundary cases and straight-through gradients
at every depth. Audit updates and all raw choices independently.
Require fresh replay of the final readouts from actual bytes, logits
on disposable examples, and losses within 1e−5 bits. Stop on any
failed control, nonfinite value or command over 130 minutes.
