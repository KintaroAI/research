# F211 · Can short intervals improve TinyStories prediction?

**29 December 2026** · [Reading saved states](../00208-attention-menu/README.md)
· [Frozen language comparison](../00189-search-transfer/README.md)
· [Tiled search](../00180-search-tiled/README.md)

F208 improved head output reconstruction on both open captures.
The best calibrated schedule gained less than 1% over a width rule.
Every first- and second-layer head chose to favor short intervals
in the width-only calibration. Check whether that simple bias helps
ordinary next-byte prediction after integrating the sparse read into
all four layers. Earlier layers can now change the later questions.

## Inputs and policies

Freeze both original F157 Dense models on F189's 32 open report
rows 256–287. Each start sees the same 262,144 targets. Use F146
validation for admission. Fix F208's exact per-head choices by hash
and check them against its archived validation errors. No new
fitting, embedding shifts, training, closed exam or tuning on these
report rows. These passages were previously measured in F189.

Each head shares the F189 four-leaf beam across 32 consecutive
queries using the first query alone to choose addresses. Preserve
the 128-byte previous block and the causal part of the current
block. Partition each rejected interval into equal chronological
groups. Use mean keys and mean values, add the log group size to
each score and normalize once with the exact votes. Keep eight
groups per interval whenever fewer than 16 intervals were rejected.
Otherwise, with C rejected intervals, allocate exactly 8C groups.

* **Full** and **Time8** use F189 directly. **Uniform** uses the new
  variable-count implementation with eight groups everywhere to
  check numerical agreement and isolate implementation overhead.
* **Early** is primary. In the first two layers give 32 groups to
  each of the shortest floor(C/5) intervals and two to each of the
  longest four times that many. The rest keep eight. Use Time8
  counts in layers three and four. **All** extends the short rule
  to those layers. Ties follow F208, wider first and earlier first
  within a width before applying the priority.
* **Static** and **Tuned** transfer the sixteen F208 profiles per
  start unchanged. Static uses width alone after the common beam.
  Tuned may also use the quantized score of a rejected parent.
  Unlike F208 that extra signal comes only from the first query
  of a tile. Each of the 32 queries still computes its own
  attention weights.
* **RandomEarly**, **RandomAll**, **RandomStatic** and **RandomTuned**
  perform the corresponding selection then permute its counts
  among the same rejected intervals. Preserve every count and
  the gate work. Use one fixed permutation per start, layer, head
  and tile from NumPy default_rng seeded by [211, start, layer,
  head, tile] with zero-based indices. Reuse it across passages
  and policies. No future query influences the allocation.

## Work

Build the dyadic mean table once per layer per prompt. Reuse
F189's four-byte and coarser means and add two-byte means. The
original positions supply singletons. Only complete intervals
before the local window may supply summaries. At most nine nodes
compete per beam depth. Count those scores once per tile. Use
bounded integer buckets and cumulative sums for score priorities.
Assign output positions by a prefix sum over group counts.
Neither the ranker nor the new attention rectangle scans all
leaves per query. The rectangle contains only local positions,
opened leaves and allocated summaries, including padding. This
gives O(n log n) prompt work at fixed width, with an O(n) mean
table and O(n log n) batched temporary storage.

F208 recovered one child score per parent by subtraction for a
single query. That identity cannot supply the next 31 readers'
parent scores for free. Here compute **all** allocated child dot
products. Report useful votes, padded pairs, direct beam probes,
extra mean construction, ranking and packing work separately.
All sparse arms have equal final slot counts. New and original
indexing costs differ. Give a separate conservative scalar-work
allowance for schedule construction and the permutation gather.
For each head and tile count two bounded beam sorts using the
sum of twice each candidate width squared. Allow 64 scalar
operations per padded parent for the new chronological allocation,
eight per histogram bin when needed and one gather per parent
for the shuffled controls. Allow twelve scalar operations per
summary slot for packing versus three for original Time8. This
is an explicit planning allowance, separate from vector work
and measured wall time. Count single-position summary groups
on the first prompt to make changed exact access visible.
Do not infer speed from the slot budget. Include plan preparation,
one synchronized FP32 batch-one measurement after warmup and peak
allocation per arm on the same device. Treat timings as descriptive.

## Admission and verification

Pin F157, F189, F208 and the target sequence. Verify uniform
behavior on equal keys, recovery of original Time8 logits to
0.0001, exact slot counts and coverage, frozen profiles, and
independent direct FP64 reads on real validation heads using
the current query after the tile start. Check suffix invariance
inside a tile, response to an actual edit and score normalization.
Require native validation loss under one bit per byte. Stop on
failed admission, nonfinite scores, changed inputs or twelve
minutes per command. Compare Full and Time8 aggregates to F189
within 0.0001 bits/byte. The first 2,048 positions have fewer
than 16 rejected intervals. Require all sparse arms to agree with
Time8 there to 0.0001 in bits per byte and exactly in byte errors.
Verify every saved score on rerun and check statistics independently.

## Decision

Report bits per byte, byte error, quarters and paired 95% intervals
over whole rows using 10,000 shared bootstrap draws with seed 211.
Report how much of the input can use nonuniform schedules, and
give the final quarter separately. F189's archived Time16 and
Key are higher-slot context only.

Follow F189's quality margin. Early must be within 0.05 bits per
byte of Full and gain at least 0.005 against both Time8 and its
own randomized allocation, with positive lower bounds in both
comparisons. Both starts must pass. One pass is inconclusive,
none is negative. Apply the same descriptive checks to All,
Static and Tuned. Only attribute an extra advantage to Tuned
over Static with at least 0.005 gain and positive lower bounds
on both starts. Keep the primary decision unchanged.
