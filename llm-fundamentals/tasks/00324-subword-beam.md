# F336 · Does grouping related leaves help a budgeted descent?

**Offline quality probe · CPU only**

[F331](../00331-subword-neighborhood/README.md)'s frozen dictionary
found 45.77% relevant passages in the top ten of 372. It scored every
leaf. Can the same query find those neighbors by following a small
number of branches? Compare a chronology-preserving tree to reorganization
when idle. Keep the query path, representations and number of scored
vectors identical. Do not infer a language-model benefit.

## Four arrangements

Reuse the F328 panel and F331 Fit addresses. Restore each set of
32 dictionary IDs from 48 bytes into a unit vector with F286's 32
frozen tables. Each of 768 queries gets the 384 passages at the
opposite marker position. Do not give grouping or search any label,
marker ID, original excerpt, category or information on which passages
earn credit. Use shard and row only to define source order. A gallery
is a set of independent stories. Its source order has no coherent
history. No closed exam, updates or training.

Make one exact balanced binary tree per bank, split to depth seven
(128 nodes containing three leaves each). Build each parent vector
by summing the unnormalized child sums and normalizing at the end.
Round internal unit vectors to FP16. Keep original fitted leaf keys.

* **Order** halves contiguous source records.
* **Shuffle** uses the same tree after a fixed random permutation of
  the source records (seed 3361 plus bank index).
* **Grouped** halves each node using similarity. Start with the record
  least similar to that node's mean. Choose a second seed least similar
  to the first. Partition by difference in cosine to the two seeds.
  Recompute each half's unit mean and repartition by the difference
  to these two means four times. Use a median partition each time to
  preserve size, breaking ties by stable source order. No discarded leaves.
* **Miswired** uses the Grouped sets and transitions but permutes
  the leaf vectors in a separate copy used only for making parent
  summaries (seed 3363 plus bank index). Read the real leaves.

The root needs no score or stored vector. Visit the two children of
the root. Retain up to B children with the highest cosine to the
query globally at this depth, and score only their children next.
After seven such choices decode and score the three keys at each
surviving node. Take B = 1, 2, 4, **8**, 16, 32, 64, 128. Independently
verify the exact node and leaf counts and trace membership. For B=8
this costs 2+4+8+4×16 = 78 internal scores and 24 leaf scores, versus
384 for a flat scan. As history grows, this particular query at fixed
B scores O(B log N) nodes. Charge hierarchical storage, creation and
all scores separately. A full-budget diagnostic deliberately visits
more nodes than flat search. State exactly what preprocessing is
offline. This is no wall-clock speed or online update guarantee.

## Controls and evaluation

Compare with the frozen flat ranking. Include random subsets per query
of (i) the same number of leaves and (ii) as many leaves as the entire
budget including internal scores, capped at 384. Use common nested
permutations per query (seed 3365). Issue the full query before
excluding the other occurrences of its noun. Within the scored leaves,
rank different-word candidates. Missing results count as zero. Fractional
ties as F328. Report precision at ten by group and overall, and recall
of the flat top ten (overlap of fractional memberships, divided by ten).
For B ≥ 8 even excluding all twelve same-word passages guarantees ten
possible results. No marker enters the search. This is a post-search
evaluation filter.

At **B=8** require Grouped to reach 50% recall of the exact ten, exceed
Order, Miswired and the cost-matched flat subset on recall, and retain
at least 85% of the full precision gain above chance (36/372). Test
differences over whole galleries with F328's paired 5,000 orientation-
stratified draws. Require positive 95% lower bounds for advantages,
and lower bounds at or above both fixed thresholds. A point failure
is negative. An interval miss alone is inconclusive. Shared banks induce
dependence. These are descriptive screening intervals conditional on
the two trees. All other budgets and per-group results are diagnostics.

## Before scoring

Reproduce F331's 768 pooled scores and F328 exclusions. Validate the
top-ten scorer with a perfect and a constant encoder. Require balanced
partitions, correct sums, complete coverage, known paths to separated
synthetic clusters, sane ties, empty candidates, and a failed unvisited
lookup when deliberately scrambling summaries. Full paths must exactly
reproduce the direct leaf scores and precision under every arrangement.
Stop for a prerequisite failure, nonfinite scores or a stage exceeding
twenty minutes. Repeat deterministically and independently reconstruct
search paths and metrics from stored partitions and messages.
