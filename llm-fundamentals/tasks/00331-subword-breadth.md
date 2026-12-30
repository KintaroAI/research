# F343 · Spend 1,024 bytes on a wide or a precise tree?

[F324](../00324-subword-deepcopy/README.md) recovered 68.97% of 256
subwords with one Plain root. Keeping both 128s recovered 91.84%
for twice the bytes. [F266](../00266-subword-precision/README.md)
showed a 64-ID reader lost little accuracy when rounding only the saved
message to eight bits. What if we split the passage but halve precision?

## Frozen comparison

Keep both F324 writers, their original messages, readers and 512 open
report passages. No training, no side information specific to a passage.
Use the fixed F266 scalar bins for 8/4/2/1 bits. Quantize only the saved
level. Use the original FP16 transmission inside the free descent.
Each message has two slots of 256 values. Report actual serialized
length and the number of slots a reader would have to process.

| Saved messages | Bits per component | Total slots | Bytes |
|---|---:|---:|---:|
| One × 256 | 16 | 2 | 1,024 |
| Two × 128 | 8 | 4 | 1,024 |
| Four × 64 | 4 | 8 | 1,024 |
| Eight × 32 | 2 | 16 | 1,024 |
| Sixteen × 16 | 1 | 32 | 1,024 |

**Primary** · Compare two 128s at eight bits with one 256 at FP16
for Plain. Select this before opening any rounded outputs. Require
at least 90% correct subwords, a ten-point gain with positive lower
95% paired bound, and 30 points over an unrelated donor. Ten points
would recover nearly half of the gap to keeping both FP16 halves.
As a retention check require a loss of no more than five points
versus the full-precision two-packet read. Compare every other setting
by the same measures descriptively, including the Random reader.

Keep one 256-ID passage as a resampling unit. Use 5,000 resamples of
512 passages with seed 3431. Count correct IDs, bits per ID, entire
saved spans correct, whole passages correct, the 100 most frequent
IDs versus the remainder and the first occurrence of each distinct
report ID. Separate message count from storage cost. The 448-byte
literal packed passage remains the exact baseline.

## Conditional 512-ID test

If the primary passes, read the next 256 contiguous IDs as well at
each of the original 512 starting offsets, stride 3,072. Keep every
passage in order, including any story boundaries. Group adjacent
independent messages without introducing a sixth merge. Compare
both writers at 2,048 bytes (double the counts in the table) and at
1,024 bytes (halve precision again at all but the last row). Use the
same seed, counts and checks over complete 512-ID passages.

The designated 2,048-byte comparison is four 128s at eight bits versus
two 256s at FP16 with Plain. Check 90% correct, ten points over
the paired FP16 control with a positive lower bound, and 30 points
over a donor. The fixed 1,024-byte rows are descriptive. This extension
shares half the test text with the first measurement. It asks how a
longer collection of messages behaves without any joint reading.

## Qualify and audit

Before full measurement bind the F257 open streams, F266 packing
code and both F324 checkpoints, report IDs and archives. Check both
lengths. Require at least 30,000 positions inside and outside the top
100, 512 unique passages per length and correctly aligned disjoint
halves. Regenerate the F324 FP16 packets and predictions. Test all
bit widths with independent CPU packing and unpacking on real values.
Test each layout on a small sample for byte counts and changed donor
messages. Erase the source and confirm prediction order rotates with
the donor. Stop on a failed prerequisite.

Reload in a fresh process. Require identical stored bytes, output
IDs and donor reads, and a second bits reduction within 1e-5. Check
the independent bitstream, budget, scoring, per-passage intervals
and decision on CPU. A mismatch or interrupted study is inconclusive.
The closed exam stays sealed.
