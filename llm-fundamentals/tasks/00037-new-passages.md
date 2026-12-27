# 00037 · Does the suffix tree win on other passages?

**2026-12-27** · [F00050](../00050-new-passages/README.md)

[F00049](../00049-cautious-branches/README.md) increased the weight of
shorter contexts after a failure on the original development probes. Test the
chosen rule once on different open passages. Use frozen predictors on CPU.
Only the causal mixture beliefs can change. No fitting or tuning.

## Two separate checks

1. **Primary.** Take the first 32,768 contiguous bytes of each F00040
   `end-S` and `end-G` test, preserving row order and every byte at row
   boundaries. These were open evaluation passages in the earlier
   Transformer work. None of the models here trained on them.
2. **Separate confirmation.** Use the final 12,288 characters of the
   normalized last tenth of Tiny Shakespeare and the first 12,288 characters
   of normalized GPT-4 TinyStories from data00 rows 10,000–14,999. The S
   tail begins after the normalized F00025 raw probe. Keep this result
   separate from the primary decision. Neither text is a closed exam.

Verify the F00033 corpus and F00040 identities, sample hashes and absence
of repeated 128-character substrings within each passage, between passages
and against all original F00033 training and probe texts. Also check the
tail against all F00040 texts in their original order and the normalized
F00025 Shakespeare prefix. Check the mixed streams against training too.
Short phrases can recur.

| Passage | SHA-256 |
|---|---|
| Primary S | `eeb0e4b4bb8d76db064bb6bb77662cacca5d7246cc704ae8abe6ef1b8fbf8991` |
| Primary G | `9618cabad1b90821ae4b6af3eab9a26315808512d9e3a0a1952d233c75d3bde3` |
| Tail S | `29a478e20c7785c3f11f79ac8642fff0c1a2b1f566eee109dd626713163fbd1b` |
| Tail G | `7dff0680cff58f9566368403d8ddc63184d1b3a6280cacbaae8a9ea4584d55cf` |

## Targets and predictors

Score each passage alone and the two sources together at visit scales 512
and 64. For each scale use Python `random.Random(2750 + scale)`. Partition
each side in turn by drawing uniform integer lengths from half to one and a
half times the scale, truncating at the end. Shuffle the combined visit list
once and mirror its roles to start with S and then G. As in F00047 Ordered,
consume each source in its original order, picking up where it left off.
Adjacent visits to the same source form one uninterrupted passage.

Burn in eight characters once per stream. Score all 65,528 primary mixed
targets or 24,568 tail mixed targets including every switch. Keep identical
target positions for all predictors. No labels, clock or switch markers as
input. Report mean bits per character overall, by source and in the first
eight targets after a real switch.

* Compare F00049 Tree eight (8D) against F00046 Pair and Hybrid with the
  unchanged F00042 S4 and G4 weights, pooled counts and 1/256 switching
  filter. Each starts neutral and updates only after observing a target.
  Load the F00048 counts once. Also score the original 1D tree on the same
  counts to isolate the effect of weighting the parent more heavily.
* Include the frozen F00033 joint Transformer `SG-4096.pt` as a reference.
  Use the original 256-way byte probabilities and, separately, the same
  logits restricted and renormalized to letters and space. Compare systems
  with different storage, training exposure, training order and context
  lengths. The Transformer saw alternating batches and about 5.33 passes per
  source. The banks saw four passes, and the trees used one.

Use overlapping Transformer blocks starting at 0, 121, 242 and so on. Read
up to 128 inputs per block, taking logits at zero-based positions 7 through
127 to predict offsets 8 through 128. Truncate the last block to real
targets. Every scored output has 8–128 preceding characters, including the
last partial batch. Never reset at source changes. Check coverage exactly,
test prefix invariance to changing the current and later characters, and
match selected positions against single-prefix inference including block
edges and the last target. Verify probabilities and checkpoint identities.

## Decision and stopping

Require the 8D tree to save at least 0.02 bits per character versus the
better of Pair and Hybrid on **each** primary long start. It must finish
within 0.02 of the better system or ahead on **each** primary short start.
Record separately whether the 8D tree beats the 1D tree in every mixed
condition. The Transformer remains outside the pass criterion.

Finish the primary set. If the 8D tree is worse than **both** Pair and
Hybrid on **both** primary long starts, stop before scoring the tail.
Otherwise run the separate confirmation unchanged and report whether
both long margins remain positive, plus both short results. Halt immediately
on data, causality, coverage or numerical failures. Report all omissions.
The two starts reuse characters, and these tests examine next-character
prediction on familiar sources. They cannot establish semantic reasoning,
resistance to future updates or transfer to an unfamiliar language.
