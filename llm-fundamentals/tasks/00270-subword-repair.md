# F282 · Is an exact 64-ID record cheaper as a root plus corrections?

Use the identical 2,048 report blocks from [F263](../00263-subword-recursion/README.md). Fix the ten readers before looking at file sizes. Include Mean FP16 once, Mean root-only at 8, 4, 2 and 1 bits from [F266](../00266-subword-precision/README.md), terminal Sign, Ramp and Two from [F270](../00270-subword-binary/README.md) and terminal Trit and Hybrid from [F280](../00280-subword-trits/README.md). No fitting, GPU inference, frozen F280 variants or other examples.

Use the audited greedy predictions as a CPU stand-in for running each fixed decoder on a packet. Key this lookup by exact root bytes alone within the reader. Reject unknown roots or conflicting predictions for equal packets. A deployed reader must reproduce the same greedy IDs as the archived model and numerical platform. The lookup is test apparatus and must never enter the compressed files. This is conditional storage accounting. An error in a future reader can silently change unpatched IDs.

## Exact formats

Write real binary files, one per reader and policy. Each begins with a 16-byte big-endian header giving magic, version, format, reader ID, 64 positions, record count and root width. Fixed-size records need no offsets. Variable files carry N+1 unsigned 32-bit byte offsets from the start of the record area. Count all offsets, flags, tables and final padding. The protocol and 10,000-ID vocabulary are shared. Report the archived reader checkpoint size separately and the total when charged once to a file using it.

* **Direct.** Store 64 big-endian 14-bit IDs, exactly 112 bytes. Also pack each block as one base-10,000 integer in 107 bytes. Report both and the 128-byte uint16 payload reference.
* **Huffman.** Use only [F257](../00257-subword-corpus/README.md) training counts plus one per ID. At each merge take the two smallest by weight then minimum ID. Assign canonical codes sorted by length then ID. Store the 10,000 one-byte lengths once per file. Report the table-amortized case too. Compare to the ideal fractional cross-entropy under the same smoothed distribution.
* **Repair.** Store the unmodified root, a 64-bit mismatch mask with the first position in the high bit, then the correct 14-bit IDs in position order, MSB first. Always pay for the mask. Pad the last byte with zero bits. For k errors the record has W + 8 + ceil(14k / 8) bytes.
* **Switch.** Separately for each reader, use that repair record only when its padded size is strictly below 112 bytes. Otherwise store the direct 14-bit record. Include a packed bitmap before the offsets, one high-first bit per record, one for direct. No routing across readers. Report both policies and how often each path was used.

## Decision and checks

Success requires a file using repairs on at least one row that restores all 131,072 IDs with total file bytes strictly below 112 × 2,048. Show always-repair and switched verdicts separately. Also compare against the actual radix and Huffman files. Passing the fixed-width screen alone does not establish competitive text compression. Show payload, overhead, mean bytes per block, bits per ID, error histogram, direct and repaired counts, and savings or deficits.

Bind verified source digests, report order, raw packets, checkpoints and greedy choices. Match F263 Mean and F266 root16 exactly. Require all ten packet lookups to reproduce archived choices independently of row order. Test empty, final-position and full corrections, tie handling, invalid or truncated records, nonzero padding, unknown packets, damaged predictions, canonical ties and zero-frequency IDs on synthetic examples. Rebuild every byte in a fresh process. Independently parse the files, restore every ID and recompute component costs, source counts, policies and the decision on CPU. Stop on failed controls, a changed dependency, any discrepancy or command over 20 minutes. All comparisons use previously studied open report rows.
