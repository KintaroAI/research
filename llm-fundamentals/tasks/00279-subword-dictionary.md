# F291 · Do learned symbols beat fixed rounding at 96 bytes?

[F264](../00264-subword-rate/README.md) spent 12 bytes on eight
subwords with four groups per slot. At the same ratio, spend 96 bytes
on 64 subwords. Is a 4,096-entry vocabulary more useful than scalar
rounding? A distinct code at each node does not imply a readable root.
Use [F263 Mean](../00263-subword-recursion/README.md)'s three
continuous merges and compare how we store that last message.

## A matched hard channel

Each arm takes exactly 96 bytes. Use the full wire in training from
update one. No child cache, source, real-valued residuals, example
scales, extra index or calibration samples. Keep the original FP16
inner edges and the same identity straight-through root gradient.

* **Hybrid**. Repeat [F280](../00280-subword-trits/README.md)'s
  interleaved one-bit and two-bit channel on the 3090 as a local
  comparator. All arms see the same 32 rows per update in order.
* **Fixed**. Split each 256-coordinate slot into 32 chunks of eight.
  For a given chunk take the corresponding columns of the 4,096
  unused summary rows of F263, normalize each eight-vector and use
  maximum FP32 dot product, lowest ID on exact ties. Share between
  left and right at the same position. Concatenate selected unit
  vectors divided by √32, through FP16. Do not update this dictionary.
* **Learned**. Identical to Fixed, with decoder gradients reaching
  selected dictionary entries as in F262 Direct. No usage loss,
  so check for concentration after training. The same tied table is
  present in all three checkpoints. Learning the active dictionary
  touches 1,048,576 extra parameters. Each code has meaning only
  within its group and checkpoint.

Store a group in three bytes, little endian with the left code in
the low twelve bits and the right in the high twelve. Use exactly
32 groups and round-trip every symbol. Measure empirical distinct IDs,
mode frequency, marginal entropy per position, sum of those entropies,
constant fields, unique complete records, donor and one-slot swaps.
A field sees only 2,048 values on report, so even a uniform 4,096-way
distribution cannot fill the dictionary there. Do not treat the
entropy sum as a compressed file size.

## Evaluation

Use the original F270 order, optimizer and 40k schedule with hard
assignments from step one on a 3090, seed 2701, AdamW, clip one,
1k warmup to 0.00015 then cosine to a tenth. No checkpoint selection.
The objective remains four text losses plus half the average child
distance. Compare before and after training. Show validation at steps
0, 500, 2k, 5k, 10k, 15k, 20k, 30k and 40k. All 2,048 F263 report
rows are open. Keep the closed exam sealed. Report token and exact
eight-ID and 64-ID accuracy, bits per ID, effects by position and
the same reader with FP16 at the root. Pair differences on complete
report rows with 5,000 F270 bootstrap draws.

Primary success requires Learned to beat both Hybrid and Fixed with
positive 95% lower bounds, recover at least 90% of IDs, beat donor
by at least 30 points and have no constant symbol fields. Separately
check a weaker gain over either comparator. Record relative training
time with concurrent jobs disclosed. Net compression over text coding
and understanding are outside this test.

## Verification

Check data hashes, schedule, same-device F263 baseline and agreement
with the F263 4090 archive on at least 99% of token choices. Require
exact replay on this card. Check both symbol paths start identical,
all 4,096 values, padding-free packing, independent unpacking, selected
vectors, synthetic ties, swaps, gradient separation and optimizer
reset. Save packet files, initial and final reconstructions, code
tables and terminal weights. Require fresh replay of all choices from
bytes and second loss computation within 1e−5 bits. Independently
check fields against FP64 maximum scores within 2e−6, recalculate
decisions and audit updates on CPU. Stop on any failed control,
nonfinite value, replay discrepancy or command over 130 minutes.
