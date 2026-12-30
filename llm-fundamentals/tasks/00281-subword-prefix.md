# F293 · Can a language model read summary vectors directly?

[F287](../00287-subword-context/README.md) feeds restored text to
a language model. Here replace 512 older text positions with 16
continuous inputs to the frozen [F258](../00258-subword-dense/README.md)
model. Never reconstruct text on the direct path. Does this retain
useful context, especially the precise name a story introduced?

## Give the same reader a small input adapter

Use eight adjacent 64-ID spans followed by 32 unmodified IDs.
Predict the next 32, with ordinary teacher forcing. Split and
summarize the older text independently. Each of its eight messages
becomes two vectors. Feed those 16 positions followed by the 32
unmodified embeddings to the causal reader at contiguous positions.
Append only the earlier part of the true continuation when scoring
each subsequent prediction. No access to the rest of the story,
its identity, name labels or the alternative spelling.

* **Mean**. The actual 1,024-byte two-vector FP16 root of F263
  Mean after three merges, with no further transformations.
* **Hybrid**. F280's actual 96-byte wire decoded to two rounded
  vectors, with no other side channel or original FP16 root.
* **Pool**. Take two independent means over F258 input embeddings
  of 32 subwords each. Normalize each to a unit vector, then round
  to FP16. This spends the same positions and bytes as Mean.
* **Synopsis**. Use the projected query-independent 64-ID F284
  Synopsis key, two FP16 unit vectors of 256 coordinates.

Each arm receives an independent copy of the same MLP. Flatten one
complete message, multiply by 16, map 512 to 512 with GELU then
512 to 512, and scale outputs by 0.1. Use biases. Its parameters are
shared at all eight positions. Freeze the original LM, the writers,
their search projections and their vocabularies. Only the adapter
learns by predicting ordinary F257 training subwords. Use the 4090,
BF16 Flash, FP32 master weights. Cache fixed training messages
locally and fingerprint the actual packed bytes. No test training.

Take 131,072 starts with replacement from F257 train with NumPy seed
2931, eight independent permutations from the same generator. Use
batches of 128, 8,192 AdamW updates, PyTorch seed 2931, F258 optimizer,
clip one, peak 0.001, 256 warmup then cosine to 0.0001. Same starts
and orders for all treatments. Check steps 0, 256, 1,024, 2,048, 4,096
and 8,192 on 128 nonoverlapping validation examples spaced by 960 IDs.
Keep terminal weights only. This tests specific interfaces and
training budgets. It cannot rank the best achievable language models.

## Evaluation and controls

Take 2,048 open report examples at multiples of 960. Compare bits
per target across the 32 positions, the first position separately
and top-choice accuracy. Evaluate **Full** 544 real IDs, **Tail**
32 and **Recent** 48. Recent uses all 48 available input positions
for unmodified text. Include the exact suffix fitting Hybrid's
fixed-width budget, floor(8 × 96 × 8 / 14) + 32 = 470 IDs.
Full is 952 bytes tightly packed. Hybrid plus the tail is 824 bytes.
Other messages plus the tail occupy 8,248 bytes. These costs exclude
weights, scratch storage, index and writing. Include swapping the
eight messages with another passage 1,024 rows away, reversing the
eight spans and zeroing messages. Include restored full text paths
for Mean and Hybrid with their own readers and no adapter.

Separately use [F258](../00258-subword-dense/README.md)'s unchanged
512 open name probes. All gaps are 58–433 IDs, so the last 544
context IDs contain the edited name exclusively inside the compressed
portion. The tail must be byte-identical between the two histories.
Score both single-ID answers after each name. A strict paired win
requires both preferences to follow the change. Record median
half-change in log odds in bits, group results and the fraction of
Full successes preserved. Check packet identities outside the one
changed block, whether the changed packet can be distinguished,
the effect of replacing it with the opposite message, and exact
recovery of the name by the text readers on the two restoration
paths. Report diagnostics on F258's longer original context
separately. The benchmark stays open and the closed exam stays sealed.

## Decision and checks

Require Full to beat Tail on natural cost and to flip correctly
on at least half of the 512 stories before interpreting any adapter.
Require Tail to have zero wins and zero influence. **Mean is primary**.
Require positive paired 95% lower bounds on its bit savings versus
Tail, Recent and swapped, recovering at least half the Full versus
Tail gain in the point estimates. Require at least half of Full's
paired name successes preserved and positive median influence. Show
the same screens and differences to Mean for all arms using 5,000
whole-example paired resamples, seed 2931. Only count an improvement
on a metric with a positive lower bound on that metric. A lower
position count need not save bytes or time.

Bind all upstream hashes, match serialized validation or report
packets for every trained writer, F258 open choices and paired naming,
causality under changed future text, single-block and donor
interventions, a known-score case and isolated positive and zero
adapter updates. Save report inputs and predictions, actual messages,
paired scores, training history, weight and training message hashes.
Require training message regeneration, full fresh-process replay and
an independent CPU audit of paired decisions and controls. Stop at
failed checks, nonfinite results or commands over 105 minutes.
