# F374 · What does each byte budget preserve for a frozen reader?

The [F323](../00323-subword-deploy/README.md) reader could use very
large, accurately copied messages. [F287](../00287-subword-context/README.md)
found that a compact reader lost to an exact suffix. Here compare
shorter and deeper messages directly on the same open next-token
tasks. Freeze all weights. Open every message and keep the order.
No search, training, checkpoint selection or closed exam.

Use [F293](../00293-subword-prefix/README.md)'s 544-subword
histories and [F258](../00258-subword-dense/README.md)'s dense reader.
In 512 pairs just one name differs between the two versions. Count
a success when the reader prefers each version's name over the other.
On 2,048 natural histories predict 32 more subwords, giving only
preceding true targets at each step. Report paired wins, cue ID
recovery, influence beyond the cue, survival of exact-reader wins,
story target bits, first target bits and top choice accuracy.

## Stored context

For each learned writer protect 32 recent subwords, costing 56 bytes for 14-bit
packing. Write the previous 512 as four messages of 128 or eight
of 64. Discard the sources and all internal messages before opening.
Each model reads the precision it practiced. Use exactly these
arms, none chosen according to test performance.

| Total bytes | Reader |
|---:|---|
| 824 | F293 Hybrid Open, archived F280 reference |
| 824 | [F367](../00367-subword-shortbits/README.md) Hybrid, eight 96-byte roots |
| 824 | [F357](../00357-subword-bitdepth/README.md) Three, four 192-byte roots |
| 1,080 | F367 Two, eight 128-byte roots |
| 1,080 | F357 Four, four 256-byte roots |
| 2,104 | [F346](../00346-subword-fourbits/README.md) Random Four, eight 256-byte roots |
| 8,248 | F323 Eight All, eight FP16 roots, archived comparison |

Also read all 544 real subwords (952 packed bytes), the latest
470 (823 bytes) and the latest 32 (56 bytes). A 470-ID suffix still
contains every edited name by construction. Its results measure
the price of dropping older distractors as well as older useful
context. The full reader and suffix are strong controls. Compare
actual training-unigram Huffman sizes for the same histories,
charging lengths and the shared 10,000-byte codebook once across
all 3,072 histories. The separate F357 panel required 291.04
bytes per 256 subwords including the book. Count model files
separately. Reconstructing to 544 subwords preserves the full
reader workload.

## Decide

Primary test uses F367 Hybrid at 824 bytes. Follow F323's preservation
margins. Require the lower paired 95% bound for the win difference
versus Full to exceed −5 points, and the upper bound for extra story
bits to stay below 0.01 per target. Apply the same criteria separately
to the four other newly measured compressed histories. Also compare
each current 824-byte option against the 823-byte suffix, F367
Hybrid versus F293 Hybrid Open, and shorter versus deeper options at each matched price. Use 5,000 resamples
of whole story histories or edited pairs, seed 2931. Treat as
descriptive comparisons. Success versus Full alone cannot prove
a storage or compute benefit.

## Qualify

Require completed, verified source fits. Bind all input and
checkpoint digests. Reproduce F293 Full, Tail and Packed exactly.
Verify label eligibility, subgroup counts, cue inclusion and true
preceding-target alignment. Damage later targets and confirm that
the first choice and cost are unchanged. Reproduce archived bytes
and decoded IDs on 103 overlapping natural histories for each new
writer. Import F293 Hybrid Open and F323 Eight from verified archives.
Verify fixed-width packing, lossless Huffman restoration, single-edit
isolation outside the containing message and donor rotation. Supply
the same old content to both members of an edited pair and check
that paired wins fall to zero. Stop on any failed gate. Replay
all bytes and output arrays in a fresh process and independently
recount contexts, choices, scores, intervals and decisions on CPU.
Use PCI device 1, RTX 4090. Limit each GPU phase to 30 minutes.
