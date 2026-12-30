# F398 · Two shorter roots at the same 192-byte price

[F381](../00381-subword-traverse/README.md) found 97.45% of exact
quotes packed into a 128-ID root but returned 12.24% of complete
answers at the correct location. [F367](../00367-subword-shortbits/README.md)
found higher ID accuracy from shorter records with the same total
storage. Does that carry through to sparse access by a supplied quote?

## Paired comparison

Use the exact F381 inputs, order and quote positions. Store IDs
1–64 and 65–128 as two consecutive 96-byte F367 Hybrid messages.
Discard everything else before opening. The original F381
comparison uses one 192-byte F357 Three message. Both trees were
trained from the same F324 source and ordered records. Depth,
training and quantization differ. This tests the complete choice
of storage and reader at equal bytes and cannot isolate depth alone.

For the top choice, generate one normalized 128-dimensional key
from each closed 64-ID packet using the same MLP twice. Compare
each to the encoded eight-ID query by cosine times 20. Select
one packet and score its two children using its own projected
keys. Expand the chosen packet to 32-ID children. Make the third
decision from one recovered 32-ID parent, expand that parent and
then open only the selected 16-ID passage. Decode just its second
eight-ID leaf. No original children, source IDs, answer positions
or neighboring questions reach the reader. Earliest address wins
ties. Count root keys, projections, expansions and decoded leaves.

## Training and controls

Use F381's 131,072 training starts, all eight quote assignments
per record, 64 records per batch, eight passes and batch order.
All keys come from two-layer MLPs with GELU, 1,024 hidden units
and per-coordinate training standardization. Use the same shape
of quote head and lower branch heads and the smaller top key
output described above. Use F381 initialization seed 3814.
Average equal local and in-batch cross-entropy over all three
decisions. Train with true assignments and repeat with F381's
within-record shuffled labels. Freeze the writer and decoder.
Use F381 AdamW settings, 500-step warmup to .0005 and cosine to
a tenth with gradient clipping at one. Validate at 0, 500, 2k,
4k, 8k and 16,384. Stop the true fit below 25% address accuracy
at both 2k and 4k. Exempt the shuffled control. Allow 900 seconds
per fit and 2,600 seconds together with feature preparation.
Stop on nonfinite values. Incomplete fits are inconclusive.

Use all 65,536 questions in F381's 8,192 open report stories.
Record one-path decisions and whether the exact eight-ID answer
is returned at the correct location. Also report address, exact
answer and individual ID accuracy separately. Measure all reads
on the same 128-ID fragments. No closed exam.

* Compare the original F381 Three results, including one-path,
  oracle address, full prefix lookup and same-price literal.
* Compare against the shuffled fit and give the trained reader
  the same wrong queries as F381. Recount all paths from an
  exhaustive score table.
* Supply the correct address to separate available detail from
  access. Also open everything and choose by most matching quote
  positions. Diagnose the top choice by swapping the two stored
  roots while leaving the query unchanged. The selected side
  should change and the returned words should be identical except
  at score ties.
* Report F381's beam of two for each system. Rank by cumulative
  log probabilities over three choices. Keep two candidates
  until the final decision. Decode one answer.

## Thresholds and verification

Primary success requires both paired lower 95% bounds over the
F381 Three one-path result to reach two percentage points, for
joint accuracy and for answer ID accuracy. Also require at least
95% correct locations, retain 70% of possible exact answers and
beat shuffled and wrong-query address accuracy by at least 30
points at the lower bounds. Draw 5,000 paired resamples of whole
stories, seed 3981. This is one start on a reused open panel.

Before fitting, restore the prior F367 Hybrid messages and
choices and authenticate F381 outcomes. On the same 512 pilot
stories require at least 100 direct exact answers, a 30-point
answer ID loss with another story's packet, correct root swaps
outside ties, identity of sparse and full selected answers, tie
and shuffle checks and a live gradient with frozen writers.
Independently verify the feature archive, live reads and raw wires
in another process, then recount the paths, swaps, answers,
intervals and gates on CPU.
