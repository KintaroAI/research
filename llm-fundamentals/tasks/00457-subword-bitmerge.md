# F469 · Can a 28-bit message be built from two smaller histories?

[F463](../00463-subword-envelope/README.md) and
[F466](../00466-subword-keypairs/README.md) established that
a fixed 28-bit message about 48 older IDs plus 14 recent literal
IDs can help a second Transformer at the same bytes and reader
positions as 16 literals. Test whether the two messages from
consecutive 48-ID spans can communicate more useful information
when merged back into a single 28-bit message. Then reuse the
same operation one level deeper, with no further training.
Keep the closed exam sealed.

## Computation

Each leaf begins with the frozen F440 Joint writer from A.
Each consecutive 16-ID block supplies A's representation of
15 and its final embedding. Normalize the six features of a
48-ID span independently. Start from F463 JointBit's learned
leaf compressor and B's adapter. Use a shared compressor
across leaves. Freeze both language models and F440.

The new parent sees two consecutive vectors of 28 signs.
Concatenate in chronological order. A two-layer MLP with
512 hidden units, GELU and hidden layer normalization
produces 28 values. Add a residual of 0.25 times the newer
child, apply tanh, then take the signs. Initialize the
last linear layer to zero so the parent exactly preserves
the latest signs. Use the F463 straight-through derivative
through tanh. Do not supply logits, positions, leaf embeddings,
text or confidence to the merging network. The final adapter
sees the 28-bit root, followed by 14 literal IDs as before.

Apply identical training examples, optimizer, schedule,
forecast loss and update count to five arms

* **Tree** trains the leaf compressor, shared parent and
  receiving adapter.
* **Latest** trains the same architecture with a duplicate
  of the newer leaf in place of the older one. Apply that
  rule at each merge in evaluation too.
* **Broken** trains the same architecture with the older
  child from the row half a batch away, in every batch.
  Test on intact pairs.
* **Fixed** trains the parent and adapter with the original
  F463 leaf compressor frozen.
* **Direct** sends all 12 vectors from the same 96 source
  IDs to a single expanded F463 compressor without first
  making two hard messages. Copy the existing first layer
  into the newer half and append zero weights for the older
  half. Train that compressor and B's adapter. Report this
  larger model and its extra parameters as a direct comparator.

Latest and Broken match Tree's trainable dimensions and
computations. Give the other two the same targets and
optimization steps. Report parameter counts and training
times without speed claims. Include unchanged F463 on the
newest 48 and raw 14, 16, 62, 110 and 206 IDs. Include the
same 28-byte F463 Huffman suffix with six-bit count. Its
minimum code length is four so no suffix longer than 62
could fit. Its number of reader positions can exceed 16.

## Practice

Use the F257 listener region at or beyond ID 212,000,000.
Use 118-ID windows starting at offsets divisible by four.
Exclude F440's 476 held types and blank-line crossings as in
F463. Exclude windows if either leaf begins with the same
eight-ID sequence as any leaf from either evaluation panel
or the pilot. Randomly permute eligible offsets with PCG64
seed 4691 and use the first 2,097,152 distinct offsets in
order. Windows can overlap. These are new training draws
within the same split. Keep one seed.

Each fit gets 8,192 updates of 256 rows, cosine decay from
.0005 to .00005 after 256 steps of warmup, F463 AdamW and
gradient norm limit one. Use mean next-eight cross-entropy,
revealing each target after its prediction. No auxiliary
loss or practice on four leaves. At 2,048 and 8,192 steps
verify at least .02 bits saved over exchanging each entire
root between pilot stories, with the 14 recent IDs fixed.
Stop on failure, nonfinite scores or campaign end. Always
score terminal checkpoints without selection.

## Evaluation

Use the last 214 IDs of each original 224-ID F348 window,
preserving 512 pilots and 8,192 ordinary cases. Also draw
8,192 open windows from shard 44 with F466's duplicate and
canonical checks against F257 and shards 42 and 43. Use one
uniform 214-ID interior window per eligible story, PCG64
4692 and shuffle. Discard blank-line crossings and duplicate
histories or final 24 IDs. Screen a reserve of 9,216 and
exclude exact F257 training hits on any 48-ID leaf or the
last 24 IDs. Use the first 8,192 eligible. Check overlap on
F348 separately and report it. Both panels remain open.

Split each window into four chronological leaves of 48,
a recent suffix of 14 and eight forecast targets. Use both
panels independently. At depth one merge the two most recent
leaves. Test all five arms. At depth two reuse the identical
binary merge on the oldest pair and newest pair and then on
those two outputs. Test all four arms that admit recursive
composition. At each depth include controls exchanging
the older child with a story half a panel away and reversing
the order of the two children at the final merge. Keep the
newer evidence and suffix fixed for displacement. Include
direct compression with its older source displaced.
Evaluate each trained tree's latest leaf alone with its own
receiver to test compatibility with shorter inputs.

In the main evaluation, serialize and reparse every hard edge
before the next merge. Store each pair of 28-bit messages as
seven bytes. Store the final 28 signs and 14 literal IDs in
the same 28-byte format as F463. Read from disk before every
reported forecast. Report underlying intermediate bytes and
fixed model costs alongside the delivered packet.

For each depth score Old targets that occur in the older
child's text only, absent from all newer IDs, the corresponding
donor span and earlier answers, with at least one ASCII
letter and training frequency at most 400,000. New targets
exclude the entire visible source, the older donor span and
earlier answers. These slices never guide the model.

## Decisions

Primary success at depth one requires Tree to save on each panel

* .02 bits per immediate target over 16 literals,
* .01 over the unchanged F463 leaf, matched Latest and
  matched Broken, and over displacing the older child,
* .10 on Old targets over matched Latest and over displacement.

Require positive lower paired 95% bounds for all gains.
Use these smaller incremental margins because a recent
48-ID message is already present. Apply the same gates
to Fixed and Direct as secondary comparisons. Report Tree
against Direct separately, including whether its upper
cost penalty is below .02 bits on each panel.

Separately test transfer to depth two. Require .01 savings
on average and .10 on Old over both the intact same adapter
at depth one and the depth-two displaced older child, with
positive lower bounds on each panel. Also report the
reversed-order effects, raw costs, single-leaf changes,
root bit changes, distinct counts, and New target savings.
Use 5,000 whole donor-pair bootstrap draws. A point miss
is negative and a bounds-only miss inconclusive. Depth two
cannot rescue a failed primary.

## Setup gates

Require successful and intact F463 and F466 results. Reproduce
F463's original JointBit code and predictions. On both panels
require raw 110 to save .02 over raw 62 and raw 206 to save
.005 over raw 110. Require at least 200 Old targets at
each depth and .20 saved on them against the shorter raw
suffix and swapping the older raw span. All raw gains need
positive lower bounds. Check panel membership, train offsets,
hard edges, label causality, donor involutions and the
initial identity at both depths. Verify a disposable update
for each fit, frozen parameters and zero access to unused
source data. Stop before fitting on failed controls, and
requalify changes. Verify terminal outputs in a fresh
process and audit packet bytes, costs, intervals, decisions
and exposure on CPU.
