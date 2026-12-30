# F249 · Do trained readers still retrieve names in longer prompts?

[F244](../00244-path-precision/README.md) timed 16K and 32K
prompts without scoring them. [F245](../00245-path-combined/README.md)
tested trained readers at 8K. Freeze those same two pairs of
checkpoints at 5,000 updates. Test **quality** at 8,192,
16,384 and 32,768 bytes, without training or timing.

## Fixed inputs

* Choose eight of the sixteen [F242](../00242-path-transfer/README.md)
  report stories on each of its sixteen query pages in ascending
  page order, sampling without replacement with NumPy generator
  seed 249. Keep the 128 selected indices in original order.
  Also use the eight separate pilots. Use no scores in selection.
* Preserve each packed 8K prompt, including both earlier spellings
  and the two candidate answers. For each story in order, pilots
  last, take three consecutive 8K rows of real F146 report text
  starting at zero-based row 512, advancing three rows per story.
  Prepend the last row at 16K or all three rows at 32K. All four
  variants share the extension. Shift both occurrences exactly.
  Preserve 800–1,279 bytes between them and the same position
  within a block. Check whether pooling widths also stay fixed.
  Extra text can contain either name. Report those collisions.
* For ordinary text take the same F245 report windows 456–487.
  Prepend the actual preceding bytes at each length. Score only
  the original 8,192 next-byte targets per window. Longer histories
  overlap across windows. The same target bytes count once.
  This is an open development set. Keep the closed exam sealed.
* Use F244's unchanged BF16 Flash Dense and BF16 Recent and Key4
  kernels on the RTX 4090. Compute every position. Dense uses
  F231 weights and the other readers share F238 weights on each
  start. Key4 opens four paths per eligible head and query in
  the last layer. Supply no story addresses to the model.

## Admission and scope

Pin the source, fixtures and terminal weights. Apply the
[checks](00237-path-length.json) to both starts. Check geometry,
past-only behavior, visible edits, every name alignment, strict
pair scoring and direct FP64 attention on rounded pilot states
at late queries at all lengths. Check that disabling Key4 changes
outputs. Require 8K Dense to retain at least half of strict pairs
with positive median influence on each start and stay within
0.005 bits per byte of its FP32 F245 average on identical text.
Failing a setup check stops the comparison.

Evaluate native Dense first at each length. Independently at
16K and 32K require at least half of strict pairs and positive
median influence **on both starts**. Publish all Dense results
including failed lengths. Skip Recent and Key4 at ineligible
lengths. Mark any such length inconclusive for search. A pass at
one length cannot rescue a blocked or failed length elsewhere.

## Decision and limits

On each eligible length including the 8K baseline use F245's
criteria on each start separately. Require Key4 to retain at
least 80% as many strict pairs as matched Dense with positive
median influence, gain at least five percentage points over
matched Recent with a positive lower 95% bound, and cost at
most 0.005 bits per byte more than matched Dense. A pair wins
only if both full-spelling preferences strictly follow the
earlier spelling. Influence is half the swing in log odds in
bits. Report wins, gains and losses, median influence and BPB.
Use 5,000 paired whole-story and whole-window bootstrap draws
with NumPy seed 249. Text intervals are descriptive given the
overlap. Require both starts and all lengths for overall success.
A qualified miss is negative. Otherwise any blocked length makes
overall transfer inconclusive.

Recompute from checkpoint in a fresh process using alternate
FP64 reductions within 1e−6 bits per spelling and 1e−8 bits per
byte per window. Independently recount gates and summaries.
Stop for missing, nonfinite or inconsistent evidence or after
12 GPU minutes across setup, scoring and verification.

This isolates adding earlier context with fixed local clues.
It also changes positions and competing keys. It cannot show
retrieval across a 32K gap, generation quality or a speed gain.
