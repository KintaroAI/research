# F538 · Does a matching event reveal an earlier passage?

[F532](../00532-recsa-follow/README.md) started from name mentions.
Now use whole stretches of natural text, with a related event
in a separate archive. Start with a question C. Can finding an
intermediate passage B change the query so it identifies an older
passage A? Compare that with storing the original chronological
links. No draft, answer or extra language model is available.

## Two archives with separate physical addresses

Use [F478](../00478-subword-lexbank/README.md)'s two 49,152-record
banks and all 3,072 open stories. Their sources were earlier windows
in different stories. The first 64 subwords form A, the next 64 B.
Skip 96 and use the next 96 as C. Do not use the 32 future subwords.
Use F478's frozen F370 embeddings for A, B and C. Keep F478's
permutation for A. Permute B independently, seed 5381 plus bank.
Only the explicit chronology controls may access this association.
Every C runs on both banks before scoring. The source is in exactly
one, with 47,616 shared distractors. Measure matching source records
on the 3,072 present cases. Save both sets of choices for subsequent
prediction tests. A story may be recognized directly, via B, or
neither way. No claim that two steps are necessary on this panel.

Build independent F426 trees offline by median partition with five
iterations, 14 binary levels and three records per terminal node.
Keep the FP16 keys and summary format. Run each tree from the CPU
with fixed thread count. Stable score order for ties, lower physical
address on final equal scores. Normalize for each cosine. Use no
exhaustive scoring during a search.

## Exactly 2,684 comparisons of 128 coordinates

* **Wide** spends the whole budget on A with C. Retain up to 145
  nodes through depth 12, 146 on level 13 and 144 on level 14.
  Score 2,252 summary vectors and 432 individual keys.
* **Parallel** independently searches A twice with C. The second
  layout uses only two partition updates. Choose the strongest
  of the union of visited leaves. Use width 64 on every level for
  each half budget, 1,150 summaries and 192 keys. All repeated
  evaluations count. Also report the first 1,342 scores alone as
  **Half**.
* **Chain** spends one half searching B with C. Add half the
  winning unit B direction to the unit C query. Normalize and
  spend the other half searching A using this updated direction
  at every level and in final ranking. **Only** replaces C with
  the B match for the second search. **Broken** uses the same
  coefficient as Chain with the B vector halfway around the
  shuffled B bank from that winner.
* **Pointer** looks up the predecessor of the best B hit if the
  real link is retained. It spends half the budget. **Fold** uses
  [F439](../00439-subword-timefold/README.md)'s chronological sum
  as both the index key and leaf score, preserving magnitude at
  the leaf. Spend the Wide budget on this combined key. These two
  controls have additional information. Do not treat their gains
  as evidence of learning to associate passages by content.
* Supply the true B vector on present stories only as a diagnostic
  bound on the quality of this update rule. Measure the change when
  the first lookup was correct and when it was mistaken. Estimate
  how much direct and guided search agree.

The primary test requires Chain to gain 60 first hits against
each of Wide, Parallel and Broken, with a positive lower bound
against each. Secondary test compares Fold with Wide and Pointer
by the same threshold. Compute paired 95% percentile intervals
using 5,000 bootstrap draws of story identities within each of
F478's two shards, seed 5382. A point failure is negative, otherwise
a bound miss is inconclusive. Report reach, top eight and top one,
and additions and losses. Equal scores do not include the extra
storage, construction or serial latency of the search.

## Verification

Bind F478's inputs, embeddings, original folded keys, permutations
and outputs. Check the same question embedding across banks, both
visible halves on all present windows, and label exclusion from
search. Test a planted association and corrupted match, count
full and half budgets and reproduce two exhaustive reference
queries per index plus at least 95% exact self hits on 64 sampled
records from A and B in each bank. Check exact search for the
folded controls with their own magnitude convention. Stop if any
qualification fails. Rebuild and replay all searches in a fresh
process. Independently reconstruct the decision paths from saved
indices, scores, cost and paired outcomes on CPU. No fitting or
closed data.
