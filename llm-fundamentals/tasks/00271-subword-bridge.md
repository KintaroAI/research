# F283 · Can two views of the same story teach a common search key?

A natural synopsis and an adjacent continuation provide different
signals about a passage. Hold the passage, authoring model, training
cases and representation fixed. Change only which 16-ID message
each 64-ID message is matched to. Use the [F263](../00263-subword-recursion/README.md)
Mean checkpoint and the exact [F276](../00276-subword-open/README.md)
serialization. The **Synopsis** comparison is primary.

## Three matched fits

Use the [F281](../00281-subword-matched/README.md) array without
regrouping. The first 16 batches (4,096 stories) are reserved.
Train on the other 1,024 batches of 256 matched records. All
synopses within a batch start with the same hero name.

* **Next** pairs story IDs 33–96 with 97–112. No synopsis enters
  the fit. The name filter and grouping still use summary metadata.
* **Synopsis** pairs that same passage with IDs 1–16 of the dataset
  synopsis. This is explicit supervision.
* **Shift** rotates each batch of synopsis messages one row forward
  before matching. Targets have identical marginal frequencies and
  a stable incorrect assignment over all epochs.

Freeze the Transformer and cache two FP16 slots per message. Use the
RTX 4090, BF16 Flash and [F276](../00276-subword-open/README.md)'s
32-row writer batches even on training data. Flatten each pair of
256-wide slots. Reuse the [F277](../00277-subword-contrast/README.md)
FP32 map and loss. Multiply input by 16, apply 512→512→512 affine
layers with GELU between, normalize each output slot and round through
FP16. Each fit has one shared map for both sides. Use symmetric
cross-entropy over all 256 destinations and both directions, unit
length concatenated keys and temperature 0.10. Both sides receive
gradients. AdamW at 0.001 with defaults otherwise and norm clip one.
Same initialization for all three fits (seed 2831). Eight epochs
of the same minibatches, with a new permutation of the 1,024 batch
indices each epoch using NumPy default RNG 2831. Fixed row order.
This repeats the same negatives. No checkpoint selection.

## Measurements

At 0, 256, 1,024, 2,048, 4,096 and 8,192 updates test each map on
both reserved query views against passages. Use uncentered cosine
among consecutive groups of four as in F281, both directions, and
report F281 lexical controls. These data are held out from key
training only. Report variance summed over coordinates, dominant
packet fraction, distinct keys and covariance participation ratio.
Flag variance below 0.001 or dominant share above 5% as in F277.
Compare true-view performance against Shift before attributing
learning to the objective.

Score terminal weights on [F278](../00278-subword-expanded/README.md)'s
unmodified 128 hard and 512 random episodes. F281 excluded all visible
16-ID runs including pilots. Shorter phrases and related plots may
recur. The open probes and their lexical baselines are known. No
answer, hero, candidate or continuation enters an individual search
key. Never train on F278. Keep the closed exam sealed.

Map F276's 1,024 validation 16-ID messages and 256 validation 64-ID
messages, subtract their respective mean keys, and use FP64 cosine.
Also show uncentered similarity and a cyclic passage swap. Use both
directions, four choices and the hard two-choice matched rivals
including the exact-word subset. Split votes within 1e−9. Reuse
5,000 paired whole-episode draws with seed 2751. Compare the three
fits, all frozen F276 views, and all F278 lexical rules separately.

Decode the original chosen **detail** packet, never the projected
key. Report joint correct address and exact text in each direction,
partial token agreement with the true destination even when an
incorrect address was selected, and the exact gain over uniform
choice on the same candidates. Count all failures. Keep tie weights,
similarities, decoded IDs, terminal keys and frozen packets for later
compression work. A key costs 1,024 bytes if stored alongside the
1,024-byte detail. This study tests retrieval, not savings.

## Decision and safeguards

Require Synopsis on the hard rival test to exceed 60%, both directions
above 50%, and positive paired lower 95% bounds over both F276 Mean
Root and F278 character trigram Jaccard (61.04%). Report whether it
also beats Shift, Next, every lexical control and the stronger frozen
views with paired lower bounds. Do not infer general understanding
or a distinct benefit of synopsis supervision without those controls.
Some passages may not identify a unique synopsis.

Before training verify all referenced arrays, original F276 Mean
calibration and probe messages, source erasure, query isolation,
known and damaged choices, analytic contrast, both gradients,
rotation, identical initial weights and zero and positive rates.
Bind the prior F281 verification and exclude diagnostic batches.
Require fresh replay of frozen message bytes and all terminal keys,
greedy readouts and scores, plus independent CPU recount of the hard
comparison, lexical reference, decoded outcomes and decision. Stop
for nonfinite values, any failed check or a command over 40 minutes.
