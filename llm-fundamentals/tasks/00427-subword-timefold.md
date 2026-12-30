# F439 · Can one search key carry a passage and its predecessor?

[F432](../00432-subword-neighbor/README.md) found a way to spend
the last 96 comparisons. Check the preceding text of 96 candidates
instead of looking at 96 more. The fixed policy Back saved .002055
bits per next subword over Wide and chose 204 more true records in
7,680 source-present trials. Its extra 128-coordinate key per passage
added 6 MiB to each index. Try to keep that gain by summing both
keys once and retaining only one. Test changing the final scores
separately from rebuilding the hierarchy.

## Same passages, same comparisons

Use both open F432 banks of 24,576 exact 128-ID passages, the
3,840 queries from [F386](../00386-subword-confirm/README.md),
one paired present and missing trial per story and both replays
with 0 and 32 hidden IDs. Preserve physical address order. Search
sees only the 96 observed subwords. The earlier and later halves
of each record each contain 64 subwords. The later one is the
anchor. Keep the frozen F370 Random keys at update 4,096 and F258
Dense. No training or closed exam access.

Let a and b be unit vectors from the stored FP16 anchor and
preceding keys. Back's sum of two cosines equals the dot product
of a unit query with a+b. **Retain that sum, rounded to FP16,
without renormalizing for the final dot product.** A normalized
sum could reorder candidates even at full precision. Check the
difference from exact sums at the same locations as a diagnostic,
outside the measured search. Use normalized vectors to construct
internal summaries in every tree.

* **Wide** reproduces the full F432 anchor path. Search 1,022
  internal child summaries, then score 192 anchors in 64 groups.
* **Back** reproduces F432 with the same summaries and branch
  choices. Open only the first 32 groups and spend all 192
  comparisons on the 96 anchors and their 96 predecessors.
* **Fold** keeps Wide's hierarchy and its 192 eligible records,
  scoring the stored sums. It never reads individual anchor or
  preceding vectors during a search.
* **Broken** changes only the alignment in Fold, pairing each
  anchor with the previous half from the next physical slot in
  the shuffled bank, wrapping at the end. Exact text stays intact.
* **Regroup** uses Fold's identical leaf vectors. Rebuild the
  whole [F426](../00426-subword-indexbatch/README.md) balanced
  hierarchy on their normalized directions, keeping all settings
  and the same 192 leaf comparisons.

Keep two distinct finalists with physical order breaking ties.
Price the last 64 subwords of each finalist against the observed
query as in F432. Commit the winner and acceptance before revealing
any continuation. Use the same posterior update between the reader
with the whole 128-ID winner and the reader with just the query.
Each method pays for 1,214 vector comparisons and 1,302 logical
reader positions including both prices and their references.

Report the index and text bytes per bank. The target for Fold,
Broken and Regroup is at most Wide's 16,875,008 bytes including
the text. Count work for both encodings, layout and quantization,
temporary key material, traversal, pricing and prediction.
Use structural counts as the cost test. Timings on the shared
4090 are descriptive only.

## Score and decide

Average the next 32 costs per story, revealing each true ID only
after its prediction. Use savings in bits per ID over Recent for
all trials, including refusals. Report the observed difference
and paired 95% interval from 5,000 whole-story resamples with
seed 4391. Keep both gaps, paired banks and methods together,
conditional on the fixed models, layouts and source placements.
Count true finalists and winners at each gap and changes in each
direction. Show the effects of changing temporal alignment and
of changing the layout, including shifts in the visited set.

For **Fold** to pass, require all of the following.

* Gain at least .001 bits per ID with the source present over
  Wide and more than zero over Broken. Both lower bounds must
  exceed zero. Relative to Back the pooled difference must
  exceed −.001 including the lower bound. Keep this tighter than
  half of F432's observed gain.
* With no source, beat −.001 versus Recent, Wide and Back
  including lower bounds. At each gap, retain the fraction
  of true sources among the two finalists within one percentage
  point of Back or better, including lower bounds on the paired
  difference. One point is about a third of F432's coverage gain.
* Meet Wide's final byte budget, the same comparison count
  and the same reader cost.

For the secondary **Regroup** test, require a pooled .001-bit
gain over Fold with the source present and a positive lower bound.
Require the same coverage and missing-source margins versus Fold
and the same cost. Also retain the missing-source guard against
Recent. A point miss is negative. An interval miss alone is
inconclusive. Report both tests regardless of their outcomes.
These are two mechanism checks on a familiar open panel.

## Before admission

* Verify F432's **corrected** inputs and outputs by hash. Require
  both gaps and all paired bank assignments, and the original
  earlier text with every gap removed in supplied contexts.
  On each gap reproduce a subset of both price and final
  predictions for Wide and Back, at least 32 trials. Confirm
  identity of supplied and retrieved views at true addresses,
  compare wrong sources on the separate F432 pilot, and check
  that later target changes preserve the first prediction.
* Check unit-sum algebra before rounding and stable ties on
  known cases. Test a pair where forgetting vector magnitude
  reverses the order. Force a real temporal match, then break it.
  Require all vectors finite, real permutations, known layout
  recovery, equal comparison budgets, true removal of source
  keys for Fold and successful exhaustive ranking on at least
  16 real examples for each hierarchy. Check the lossless cost
  arithmetic and verdicts at known margins.
* Require exact F432 baseline recovery on every trial. In a
  fresh process replay all layouts, ranks, decisions and costs.
  Separately on CPU verify alignments, placement and score
  arithmetic, membership, exposure, pricing, mixing, costs,
  intervals and both decisions. Stop on failed setup or
  incomplete verification. No variants selected after scoring.
