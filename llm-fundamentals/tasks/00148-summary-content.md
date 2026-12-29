# F160 · Do the older summaries need to match the text?

**29 December 2026** · [F156](00144-story-normalized.md) · [F157](00145-story-normalized-long.md)

On the first start, erasing pooled history cost about 0.01036 bits/byte
at 8,192 and 0.00011 at 2,048. This motivated the test. Erasing both
keys and values also changes the competition for attention. Do real
summaries from unrelated stories work just as well? The first start is
exploratory. Fix the protocol before using second-start long results.

## Frozen comparison

Require both verified, healthy Dense and Cross primary pairs in both
studies, their registered F151 normalization, source and schedule hashes
and exact final checkpoints. Test only Cross after 100k updates, seeds
1461 and 1462. Use one RTX 3090 for all four readers. A 4090 may replace
it with a fresh preflight and a single device for the entire study.
No updates, sampling, fitting or closed data.

Score all 8,388,608 report targets for each reader at native shape,
8 × 2,048 or 2 × 8,192. Keep positions, recipient bytes, next-byte
labels, Flash attention, BF16 projection and FP32 cross entropy fixed.
Use each reader's original normalized forward path in three conditions.

* **Intact** uses the reader's own summaries.
* **Erased** keeps the slots but zeros older keys and values, as in
  the original evaluation.
* **Donor** replaces older pooled keys and values at every layer by
  those from an independent validation stream at the same layer, head,
  block and age. Leave empty slots empty. Use the recipient's own
  queries and local path throughout. Later local activations may change
  as a consequence of earlier replacements. Compute donor states in
  an ordinary intact forward pass before any report scoring. Donors see
  no report activations, targets or future tokens in a pooled prefix.

Verify the same previously audited, document-disjoint validation and
report streams against both setup manifests and cache digests. Group
each stream into consecutive 8,192-input chunks. Pair the 1,024 report
chunks to 64 validation chunks with NumPy default_rng(160).permutation(64)
repeated 16 times. Split each pair into four aligned rows at the shorter
length. This matches target bytes, donor bytes and offsets across seeds
and lengths. Rows may start inside a story or span several stories.
Every donor is used 16 times. No donor selection from scores.

## Qualification

Recheck all prerequisites for any change. Use separate validation
batches for the recipient and donor pilot at each native shape. The
pilot uses no report outcomes. For every checkpoint do the following.

* Compare the complete swapped logits on one native CPU FP64 pair to
  explicit block matrices, independent Q/K normalization, direct means
  over older donor ranges and masked softmax. Require max error <1e-7.
* At native GPU shape require exact equality for self-copy versus
  intact, injected zeros versus erased, and all three conditions before
  query index 256. A donor edit from halfway onward must leave swapped
  logits unchanged before halfway plus 256. An edit of the recipient
  from halfway must preserve its prefix. Editing the donor's first 128
  bytes must affect some later logits. Check all four pooled layers.
* Score the correct target and a rotated wrong target through the same
  loss and top-one readout. Require all correct with less than 1e-5 bits
  on oracle logits and all wrong with more than 20 bits when rotated.
  Compare actual losses to direct log-sum-exp minus the target logit
  within 2e-6 absolute plus 2e-6 relative in nats. Reproduce the archived
  validation bits/byte within 0.0001 on all readers. Require zero split,
  donor assignment or input alignment errors at both lengths.

## Decision and limits

The primary contrast is **donor minus intact** mean bits/byte at 8,192.
Higher means matching the recipient's earlier text helps. Use the
[F156](00144-story-normalized.md) practical summary margin of **0.005**.
Count this as material evidence for matching only if each long start
clears or equals that margin with both paired interval lower bounds
above zero. A clear erasure cost (at least 0.005 per long start) with
both donor-minus-intact intervals inside ±0.001 on each start is
consistent with generic nonempty summaries being sufficient here.
Otherwise call the primary distinction inconclusive. Report all signs
and magnitudes even below the practical margin.

Use 2,000 paired percentile resamples of the 128 consecutive report
blocks of 65,536 targets (seed 146, 95%). Separately resample by the 64
validation donor chunks, keeping 16 uses together (seed 160, same count
and limits). The first view conditions on the donor bank. The second is
a sensitivity check for reuse. Neither provides independent replication
or accounts for every story boundary. Report the same contrasts at
2,048, erasure minus intact, donor minus erasure, and the paired change
in the main contrast from 2,048 to 8,192 for each start. Also describe
accuracy, the first 16 queries of each 128-byte block versus the rest,
and position bands starting at 0, 256, 512, 1,024, 2,048 and 4,096 where
available. Position does not identify the distance of a dependency.
Different lengths also change training rows and optimization history.

Reproduce original intact and erased report bits/byte and the erasure
difference within 0.0001 each. Verify the frozen identities, assignment,
coverage, unaffected early scores and all decisions from saved block
loss and hit totals. Stop on a failed gate, changed input, nonfinite
score, OOM or eight minutes of combined preflight and measurement,
excluding the admission wait and CPU review. There are 6,144 main
forward batches plus 128 validation batches and short controls. Even
at 30 ms per batch this leaves over four minutes for setup and checks.
A failed or incomplete comparison cannot decide the question.

Donor summaries preserve natural scale and available positions in
distribution. They also change the actual keys, scores and attention
mass. A penalty may reflect incompatibility with the recipient as well
as loss of useful content. Do not claim semantic understanding, recall
over 8k, or equivalence of attention probabilities.
