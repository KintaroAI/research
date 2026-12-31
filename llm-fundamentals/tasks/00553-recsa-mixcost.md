# F565 · What does a second search cost at the same reading budget?

[F555](../00555-recsa-blendlist/README.md) found that two smaller
searches together predicted better than either full one on the
same stories. Counting tree nodes and posting visits separately
leaves open the actual cost of that improvement. Use
[F557](../00557-recsa-liverank/README.md)'s on-demand Found
comparison with the original Shared reader. Keep all models frozen
and the closed exam sealed.

## Compare the complete path

Both open F542 banks store 49,152 passages of 128 subwords.
Ask all 3,072 questions in each bank, where the source is present
or missing. Use the given interruption, 96 hidden subwords, 96 visible
subwords and 32 next-subword forecasts with prior outcomes revealed.
No address label or outcome information enters either search.

* **Even** reaches 192 leaves, beam 64. **Tree** uses beam 29 and
  reaches 87. Follow F555 child order, retaining earlier slots on
  internal ties. Break ties at the leaf ranking by smaller address.
* **RareKeys** uses 16 clues. **Lex** uses eight. Both use the first
  16 addresses per clue, the same minimum of 16 records and the
  full weighted lexical score for each candidate.
* **Mix** alternates Tree and Lex in rank order. **Wide** alternates
  Even and RareKeys. Start with the tree and skip repeated addresses.
  Keep exactly 16 distinct nominees. Share the query embedding.
* Compare the original NumPy tree traversal and a compiled single
  CPU thread over the same FP16 nodes and keys. Require identical
  visited leaf IDs in order and identical 16 finalists at both beam
  widths for all 6,144 trials. Convert half values in the dot product
  and accumulate in FP64. Record any numerical limitations. Use the
  same native lexical index for both combinations.

The same F548 Found checkpoint chooses two of 16 for each search.
Compute both half keys for only these 16 from the original records.
Use the F557 inputs and F546 Shared weights. Time all six native
choices plus NumPy Even, NumPy Mix, Recent alone and Mix with Exact
cosine in place of Found. The last comparison isolates the ranker.
Compare the actual choices and all per-target costs against F555 and
F553. Accept absolute rounding differences up to 2 × 10⁻¹¹ bits.

## Timing and decision

Warm up all ten paths and rotate them over ten rounds. Reuse
F557's F542 sample, 64 per bank without replacement, seed 5501.
Check exclusive GPU compute on one RTX 4090 at round boundaries.
Use one CPU thread, serial indexes, and synchronized timing of
query encoding, traversal, postings, alternation, feature
preparation and selection, transfers and full reader scoring. Keep
checks outside timing. Include separate cold index construction,
shared records and key construction, persistent allocations and
temporary half keys in the report. Exclude compilation, bank
construction and model loading from serving times.

**Primary** tests native Mix with Found. Require a median paired
total time ratio at most 1.25 against **each** native full single
search with Found and at most .95 against native Wide. Separately
require a ratio at most .95 against NumPy Mix to call the compiled
traversal a practical improvement. Report both decisions. A valid
timing miss is negative for that comparison. A failed correctness
check blocks speed claims. Short arms, Exact and Recent are
descriptive. Reuse prior paired prediction evidence only when
decisions and prices reproduce. These are batch measurements at
one supplied interruption and one bank size.

## Controls

Before admission check the real stored trees, orders, keys and
forecasts in both banks. Replay at least 32 actual questions per bank
through each path. Recover reference beam and shortlist order, every
lexical counter and every forecast. Verify deterministic ties and
duplicates. Damage candidate order or record assignment and require
a changed list. Check time thresholds and allocation counts.
Stop at any discrepancy. Repeat the full validation from scratch
and independently audit selection, work, saved forecasts and timing
decisions on CPU. Reuse recorded timing observations in verification.
