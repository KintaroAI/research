# F444 · Can a small search tree replace F441's full scan?

[F441](../00441-recsa-locate/README.md) tested a name-specific
locator at one query per story. Its initial results suggest a useful but
expensive shortcut. Can the same reader exploit a second, content-based
hierarchy on top of its ordinary chronological attention? Keep the two
purposes distinct. Use one index to find an address and the ordinary
RecSA tree to combine that group with the history.

## Protocol

Take the archived F441 validation and candidate inputs, same frozen
locator and F420 Learned reader. Use all 128 paired stories at 4K
and 16K in both Lead and Gap. No new training. Require exact reproduction
of the scan scores and the first four reader pairs before proceeding.

Build a balanced binary tree separately over the eligible candidate
embeddings of each observed prefix. The query cannot influence it.
At each split give the lower child floor(m/2) keys. Store a normalized
mean of all descendant embeddings. At a singleton keep the exact vector
and carry it down to the last level without new children. Ignore empty
nodes. Use the same depth ceiling log2(m) and beam of eight for all
strategies. Expand all live children of retained nodes. Keep the eight
highest cosine scores, breaking ties by left to right order. Report actual
number of scored vectors including singleton carries, and the common
upper bound. At the leaves most similar wins. Force that one group at
the final question just like F441. No score adjustment or answer hints.

* **Time** splits the chronological order.
* **Shuffle** uses a fixed permutation per prefix, independent of embedding
  or answer. Seed 4441 plus case number times 128 plus row.
* **Group** recursively repartitions. Start with the vector furthest
  from the mean, find its furthest partner, and project onto their
  difference. Split by the median with deterministic tie handling.

This is an offline index at one causal question. A balanced build uses
linear partition work per level and O(m log m) total for fixed dimension.
Tree search costs O(8 log m). Rebuilding every prefix would destroy
that bound. Exclude no input mapping cost from the discussion.

## Decision

Primary at 16K Gap. Require Group to reach 80% of the scan's top group
hits and 75% of its strict two-edit wins, at most 25% as many dot products
across the panel, and retain 90% of scan Lead wins. Evaluate genuine group
coverage at the final address, distinct from winning the name test.
A separate grouping benefit needs at least five extra exact-group hits
and a positive paired 95% lower bound over both Time and Shuffle, with
no fewer strict wins than either. A missed point estimate is negative.
Only a bound miss is inconclusive. Report both lengths including the
expensive small-tree case and paired changes against scan. Resample
5,000 complete pairs with replacement and seed 4412 as in F441.

## Checks

Check archive and implementation digests. Confirm the locator inputs
are identical across the two name edits. Verify leaf identity, depth,
ties, an exhaustive beam and visit accounting with known examples.
Stop for any failure, nonfinite values or deadline. Save every chosen
address, work count, exact output score and query. Replay all scores
in a fresh process and independently reconstruct CPU references for
the traversal, cost, decision and paired readout.
