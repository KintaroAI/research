# F426 · Can we build the same useful tree at a quarter of the cost?

[F421](../00421-subword-timeread/README.md) found 71 older name
pairs by searching a similarity tree and reading the two records
before the winner. Time order found 50 with the same walk. Building
both similarity indexes cost 5.94 seconds against 0.38 for time,
and [F416](../00416-subword-twotrees/README.md) spent 101 seconds
on 36 rebuilds. Can grouping in parallel preserve the actual decisions
while removing most of this cost?

[F339](../00339-subword-indexscale/README.md) used balanced binary
partitions of frozen keys. [F341](../00341-subword-forest/README.md)
lost recall when the newest groups waited for merges. [F347](../00347-subword-entry/README.md)
improved late entries but left a gap to whole-bank grouping. These
reports measured agreement with a full scan. Here retain one
whole-bank tree, change only its construction and measure the final
paired prediction and time. This does not address incremental writes.

## Same neighbors and same query work

Replay F421's complete open F400 and F413 banks independently,
each with 24,576 exact 64-subword records. Keep both layouts,
spelling coins, physical-to-time mappings and all 384 + 192 paired
edits. No training or closed exam. Preserve F370 Random at update
4,096 for stored and observed keys. Use all the same F258 and F386
weights and rules. Query only with the last 96 IDs. No labels,
source, true location or alternative spelling reach the search.
Price two distinct candidates. Fix the chosen records and decision
before revealing the two versions of the input for scoring.

Use a single 13-level binary tree, 1,022 summary and 192 record
scores, then F421 Walk and Soft with the 160-subword fallback.
A win requires both versions to strictly prefer their own next name.
Report per panel and three age bands. The primary older panel pools
384 pairs at distances 160–287, where the fallback cannot see the
changed word. Report reach of the edited record, chosen story,
strict wins and retention of 175 Recent wins on the 192 near pairs.
Use the same 1,368 logical reader positions per forecast in every arm.

## Compare five builds on both banks

* **Grouped** repeats the original NumPy CPU builder. It visits
  8,191 individual partitions in Python. Sort each group by physical
  address, normalize keys and start with a key farthest in cosine
  from the group mean, then the one farthest from that key.
  Sort stably on projection along the difference, halve, recenter
  on normalized means and repeat for five projections in all.
* **Time** is F421's unchanged CPU temporal index and predecessor
  walk at the same width. This tests the simplest cheap alternative.
* **Host** batches every group at the same depth in PyTorch on CPU,
  retaining five projections and the deterministic tie rules.
* **Batch** runs the same batched operations on GPU 1. It is the
  primary candidate. Hold split arithmetic at FP64 on both devices.
* **Two** changes only Batch's projection rounds from five to two
  to test an additional reduction in work. No tuning on outcomes.

In all cases use FP16 keys with 128 coordinates, normalized sums
stored as FP16 summaries, physical IDs in the leaves and the original
CPU search. For the batched variants include normalization, host to
device and return transfers, partitioning and CPU summary creation.
Charge all work before queries. Report actual placement, path, price,
mixture and win differences. No claims about asymptotic improvements
from parallelism. Fixed-size measurements only.

## What must improve?

Primary success requires **Batch** to reproduce every Grouped finalist,
choice, admission and paired probability, without changing stored
array sizes. The median paired ratio over five timed rounds must be at
most 0.25 for complete construction and at most 0.50 for end to end.
At least four of five rounds must beat both limits. Grouped builds
accounted for about four fifths of its elapsed time in F421. Cutting
them to a quarter would bring total time to about two fifths at
unchanged query cost. Report Host as a diagnostic control to separate
CPU batching from the additional effect of moving this implementation
to the GPU.

The secondary test favors Two only if its median build time is at
least 20% lower than Batch's, at least four rounds clear the margin,
it retains at least 90% of the **count** of 71 Grouped older wins
and 95% of the same 175 Recent wins, and the paired 95% lower bound
for older wins versus Grouped exceeds −3 percentage points. Three
points is the F421 material difference, and 90% matches F341's
retention scale. Separately count overlap with the 71 actual wins.
Resample pairs 5,000 times within panel and older band, keeping
methods together, seed 4261. A point miss is negative. A lower bound
or repetition miss alone is inconclusive.

## Measure actual work

Use a single RTX 4090 in PCI bus order and fixed CPU thread limits.
Warm up all five methods, then rotate the execution order one slot
per round for five rounds so every method runs in every position.
In each round run both banks from the same in-memory source arrays,
rebuilding every index from scratch. Synchronize device calls and
use elapsed wall time, summed over panels per method per round.
Time construction including record encoding, then query projection,
search, two prices, reference, refusal, predecessor fetch, both final
views and mixing. One retrieval per pair, final views for both
spellings. Exclude corpus assembly, repeated controls, score audits
and file operations. Record device working memory during layout
construction. Report medians, ratios and individual rounds. Use
the measured trials to recompute decisions in verification as in
[F248](../00248-path-deploy/README.md), with independent fresh
inference to validate all stored predictions. No timing claims
outside the measured implementations, loads and bank sizes.

## Before admission

* Hash F421 and its model and panel inputs. Require all 576 paired
  edits and original bands. Reproduce Grouped's 71 and Time's 50
  older wins, the same 175 Recent wins, and identical paired scores
  from each reference path. Walk from known last records to recover
  all contexts. Damage them with unrelated predecessors and check
  missing older cues cannot cause distinct predictions.
* Use synthetic cases for collapsed inputs, stable ties, known
  separated groups, placement permutations and one-versus-many
  groups. Check both round counts, old placement recovery on a
  known configuration and all-branch retrieval against a dense
  scan using real keys on each implementation. Require valid
  placements, finite summaries and exact budget counts. Do not
  exclude any method based on its comparative performance.
* Verify the timing boundaries, order coverage and decision
  thresholds on controlled examples. Require identical outputs
  across all timed repeats. In a fresh process replay all methods,
  check recorded timing arithmetic and separately audit on CPU
  the layout, ranking, price decisions, predecessor reads, paired
  comparisons and verdicts.

Stop on a failing setup, incomplete comparison, nondeterministic
repeat, failed verification or campaign timeout. Keep changes to
keys, ranking, retrieval width, timing gates or models separate.
