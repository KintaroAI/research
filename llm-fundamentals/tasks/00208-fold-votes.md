# F220 · Can age alone allocate enough detail?

**29 December 2026** · [Eight old votes](../00215-remote-votes/README.md)
· [Wider last layer](../00210-span-probe/README.md)
· [Search](../00189-search-transfer/README.md)
· [Budget](../../TREE_RESEARCH.md)

Eight count-weighted means restored most of the ordinary text
performance lost by cropping a frozen reader. Neither start came
within 0.05 bits per byte of Dense. Both found just one of 128 far
name pairs. Would preserving finer detail immediately outside the
window help? Control for simply adding more votes.

## Read the whole history without searching

Keep F215's two frozen F157 readers, normalization hooks and Wide4
geometry. Each 128-byte query block sees its own causal prefix,
one previous complete block in layers 1–3 and four in layer 4,
or the entire history when shorter. Keep original positions.

* **Fold8, Fold32, Fold64** partition the remaining old prefix into
  consecutive bands from most recent to oldest. Take one old block,
  then two more, then four more, doubling until all are covered.
  Clip the oldest band at the sequence start. Split each nonempty
  band into 8, 32 or 64 adjacent groups respectively.
* **Uniform8, Uniform32, Uniform64** each use exactly the same
  number of nonempty groups for every block and layer as the
  corresponding Fold. Divide the entire excluded prefix evenly.
  For S groups over C positions, endpoint j is floor(j C / S).
  No group receives more slots than positions.
* **Unit32** uses Fold32's groups and gives every mean one vote.

Average the normalized keys and the corresponding values separately
per head. Use prefix sums and indexed differences. For each counted
mean add the log of its actual group size to the attention score.
Only Unit32 omits this. No placeholder contributes. Precompute index
positions, multiplicities and rectangular masks independent of the
input. Never materialize full-sequence attention in the candidates.
Report causal slots and allocated rectangles, including masked
future entries and unused summary positions. Charge scan work,
packing and shared mask storage separately. For fixed block and
group sizes, work over n positions is O(n log n).

## Decisions

The primary test is **Fold32 versus Uniform32**. Reuse the same
32 F146 report passages, rows 256–287 of 8,192 bytes. Require at
least 0.005 bits per byte lower loss and a positive lower 95%
paired limit on each start. Use 5,000 shared draws of whole passages
with replacement, NumPy seed 220. A point estimate below threshold
on either start is negative. If both point gains pass but a lower
bound fails, call it inconclusive. Report the 8 and 64 comparisons
and the Unit32 contrast as diagnostics.

Independently check the practical target on both starts. Require
loss within 0.05 bits per byte above Dense and at least 80% of
Dense's correct paired names on 128 medium stories. Report the same
checks for every arm, loss on the first 16 bytes of each block, and
the 128 far stories separately. Keep F210's 2,048-byte capacity for
paired tests. Score complete candidate names and require both
preferences after changing the earlier name. Compare F215's
MeanMass, Wide4 and Dense. Compare also the archived F189 Key
ordinary losses and F212 SearchBase paired effects for the same
policy. F189 used batch one. Do not use its historical times for a
speed comparison. This fixture is reused development evidence.
No training, closed exam or general claim about all context lengths.

## Wall time

Use the otherwise idle 4090 with eager FP32, TF32 off. Measure just
the frozen reader forward through all logits on the 32 report rows
in batches of two, including data-dependent prefix sums, gathering,
packing, attention and projections. Data and weights are resident.
Exclude loading, creation of reusable layouts, scoring and host
transfers. The original F215 reader builds its masks inside each
forward as usual. Warm each policy once on the same shape before each
measurement. Synchronize before and after every timed set of 16
forwards. Include Dense, F215 MeanMass and all seven candidates in
one order, its reverse, a rotated order and that reverse. Save raw
wall durations, median paired Dense/reader ratios and allocator
peaks including resident layouts. Clear cached geometry before
warming each policy. Recount timing arithmetic from the saved
traces during verification. These are fixed-size batched prefill
measurements. They do not predict training or incremental speed.

## Admission and checks

Pin F215, F189 and F212. Reproduce all Dense and MeanMass paired
outcomes on both starts. Require full name scores and ordinary
passage losses within 0.000001 of F215. Compare F189's Full
passages to the same Dense readings within 0.000001. Check every
partition for coverage, positive counts and slot equality. Verify
the unaltered 256-byte prefix within 0.0001. Later edits must
change later logits by at least 0.001 and earlier logits by at most
0.00001. Independently check pilot name scores within 0.000001.
On a late report query in layers one and four compare actual outputs
to direct FP64 group averages and explicit multiplicities within
0.001 for every candidate and start. Test FP64 dense references
on synthetic inputs, including uneven counts and suffix edits.

Stop on nonfinite values, failed admission, inconsistent replay or
eight minutes per command. Repeat all live quality scores from
reloaded models using a separate name normalization and passage
loss calculation. The verify target also runs an independent CPU audit of positions,
legal and allocated work, timing arithmetic and paired decisions.
