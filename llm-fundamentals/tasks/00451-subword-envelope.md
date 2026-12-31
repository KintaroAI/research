# F463 · Can 28 learned bits beat the two IDs they replace?

[F453](../00453-subword-rehearse/README.md) found value in
mixing older messages with a literal suffix. Those messages
cost 514 bytes apiece. [F287](../00287-subword-context/README.md)
showed why to compare against literal histories under an
actual byte budget. Test one fixed-format packet on the two
open TinyStories panels with the same **224 bits and 16
reader positions** as 16 literal IDs. Keep the closed exam sealed.

## Fixed record

Use the 62 IDs immediately before F453's forecast. Split the
earlier 48 into three consecutive blocks of 16 and preserve
the final 14 exactly. The writer may see only those first 48.
One message has 28 binary decisions. Pack them as 28 bits,
then 14 literal IDs of 14 bits each. Write exactly 28 bytes
per record to disk. Packet order identifies the passage.
Use one file per method and panel. Fixed stride and a shared
method require no per-passage delimiter or pointer. Test
length, endianness, padding, parse failure and exact bitwise
round-trip. Feed forecasts **only decoded fields read back
from disk** at evaluation. The listener converts just the
code to two soft positions then appends the 14 literal
embeddings. Replace the 28-bit field only with that of
the example half a panel away to test causality.

Count shared tables, writer and adapter parameters separately.
Report per-passage bytes and total bytes including extra weights.
Report forecast positions independently. Compare all of these

* **JointBit**, primary. Use A's frozen Joint writer from
  [F440](../00440-subword-courier/README.md). For each old
  block take its 15-ID representation and A's embedding of
  the final literal. A learned compressor sees the six vectors
  in order and emits 28 hard signs. A fresh adapter teaches
  the second frozen model B to use them for prediction.
* **MeanBit** uses the same trainable networks. Its block
  features are B's mean of the first 15 embeddings and the
  final embedding. This tests the need for a learned sender.
* **Random** freezes JointBit's initial compressor and fits
  only a listener. **Soft** uses JointBit's initial weights
  with a continuous channel throughout. Store 28 FP16 values
  plus the exact 14-ID tail and four padding bits in 81 bytes.
* **Rare** transmits the two least frequent distinct IDs
  among the 48, using F257 counts. Prefer latest occurrence
  on ties and restore chronological order. If only one ID
  is present, use its last two occurrences. Score the two
  received IDs as literal embeddings and with a trained
  two-position adapter. **Tail** adapts the actual two IDs
  immediately preceding the last 14 with the same network
  as Rare. Both pay the same 28 bytes as JointBit.
* Direct last 14, last 16 and all 62 IDs, packed to 25, 28
  and 109 bytes. Include the 62-ID control with all 48 older
  IDs displaced. Also use [F282](../00282-subword-repair/README.md)
  training-count Huffman with a six-bit count, the longest
  fitting contiguous suffix, and zeros to 224 bits. This
  can buy **more** reader positions at the same byte cost.

The coding convention and model identity are shared. No
attention or trainable lookups can consult the uncompressed
text at test except when writing a packet. The original
62-ID histories and targets stay in the audit data only.

## Training design

Normalize each of the six features independently before a
two-layer compressor with 512 hidden units, GELU, layer
normalization and 28 tanh outputs. Forward hard signs
use ±1 and propagate the tanh derivative. The decoder has
512 hidden units, GELU and two 256-dimensional outputs each
normalized to the RMS scale of B's embedding table. Rare
and Tail input two normalized embeddings instead of 28
values. Use one seed and identical initializations where
dimensions agree. Minimize mean next-eight cross-entropy.
No extra loss. Freeze both language models and old writers.
Train all six fits for 6,144 updates of 256 examples using
F453's optimizer with 192 updates of warmup to .0005
and cosine decay to .00005. Check finite diagnostics,
nonzero gradients to trainable parts and immutability of the
rest. Always score terminal weights without selection.

Use the F440 listener offsets with 48 earlier IDs as in F453.
Keep complete 72-ID windows in the listener region starting
at or beyond ID 212,000,000. Exclude the 476 withheld types
and blank-line crossings as before. Omit the first two IDs
at use. Exclude examples whose old 16-ID blocks start with
any of the first eight IDs **as a sequence** of an old block
in the open reports or pilot at this new alignment. Sample
1,572,864 of 1,794,495 eligible offsets in PCG64 seed 4631
permutation order without replacement. Windows can overlap.
At 1,536 and 6,144 updates log loss on the separate 512 pilots
with original and displaced representations. No model
choice, stopping or positive claim depends on a pilot.

## Decisions

Use all 8,192 F348 and 4,096 F430 cases with the same fixed
donor pairs as F453. Score the eight immediate targets by
teacher forcing. Delayed targets start after 16 visible IDs.
Measure Early repeats unique to the first 32 of the 48,
absent from the donor's old 48 and previous answers, with
at least one ASCII letter and training frequency at most
400,000. The two panels have 1,932 and 791 eligible targets.
New targets are absent from the entire 62-ID input, old
donor context and earlier answers. There are 28,553 and
14,670 such targets. These masks are for scoring only.

Primary success requires JointBit to save **at least .02 bits
per immediate target** versus raw 14, raw 16, Rare literal,
Rare adapted, Tail adapted and displacing its own code. On
Early repeats require at least .20 against raw 16 and the
displaced code. Every comparison must have a positive lower
paired 95% bound. Both panels must pass independently.
Use 5,000 PCG64 bootstrap draws of story pairs, preserving
donors. A missed point is negative and only missed bounds
are inconclusive. Use the same criteria on MeanBit, Random
and Soft as secondary diagnostics. Only fixed 28-byte
methods can claim the storage result.

Separately assess a learned-writer advantage by requiring
JointBit to beat MeanBit and Random by at least .02 each
with positive lower bounds on both panels. Report all
costs, including versus Huffman, delayed targets, New and
first targets. Count distinct codes, per-bit occupancy,
the number of constant bits and pairwise donor bit changes.
These do not establish emergence of semantic categories.

## Stop before fitting if the task is unsuitable

Require F453's verified immediate mixed benefit and intact
F440 inputs and checkpoints. Reproduce F453's raw 16 costs
and sampled logits from the new serialized path exactly.
Require raw 62 to beat raw 16 by at least .10 bits and on
Early repeats to beat raw 16 and displaced 62 by at least
.20 each. Require raw 16 to beat raw 14. All four need
positive lower paired bounds on each panel. Check every
exposure and hard field, e.g. bit changes with literals
fixed, untouched suffixes on displacement, first-target
causality and hard-only gradients. Verify thresholds and
donor pairing on synthetic cases. Stop on failed setup,
nonfinite results or campaign end. Requalify after changes.
Verify all delivered bytes and scored forecasts again in
a fresh process. Independently audit on CPU.
