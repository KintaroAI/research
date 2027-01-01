# F619 · Train one recursive merge to preserve a route

**Approved 1 January 2027.** Stop on completion or by 01:51 UTC on
2 January, including verification and handoff. One four-way comparison,
one seed 619 on the 3090. No closed exam, reader training or changes
to E5. F618 at width 32 stays the primary reference. Defer width 44.

## Data and controls

Prepare only SQuAD 1.1 training data from the public Stanford archive.
Verify SHA-256 3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955.
Split articles once with seed 619 into 354/44/44 train/development/test.
Use one 120-WordPiece window containing the first answer, favoring balanced
margin and using F615 stride 112. Share repeated windows. Remove exact
question and window token overlap across splits and with the F615
evaluation cache. Document any remaining exposure risk. Preserve E5
revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd and prefixes. Require
5% top-one or better out of 256 and a drop with swapped queries per
split. Test correct and damaged evidence on the suite, real F618 parity,
tails, tie order, a planted path, both slot costs, child gradients and
no changes to the source vectors before fitting.

## Comparisons

Use the exact F615 leaf cache, F444 visible similarity permutation,
four distinct source addresses ranked by best window and F611 suite.
Always retain originals. Use a single shared operation at every depth.

* A. F618 normalized means of two children (pairs in float64, then
  float32). Open 32 groups of eight, 16 groups of four and eight pairs.
* B. Same search with a learned scalar gate between children.
* C. Same search with a small Transformer predicting a residual around
  the normalized mean. Zero initial correction. Start B uniformly.
* D. Two 768-dimensional output vectors. Map four input vectors to two
  by conditioning each half's normalized mean on the whole group using
  the same type of Transformer. Repeat with two adjacent two-slot
  messages. Rank each node by its stronger slot. To match comparisons,
  start with groups of 16 and open 16, 8 and 4 nodes successively.
  Each stage has the same comparison ceiling as A, including 16 final
  windows. A trailing empty slot incurs no dot product. Count real work.
  D0 runs this same grouping and maximum rule with zero correction.
  D versus D0 isolates learning. D versus A also changes grouping.
  No extra learned arms. At each rank use earliest original window for ties.

Use groups of 1,024 short windows sorted independently of questions.
Optimize only two recursive merges on SQuAD. Sample the same 128
questions per update across arms, excluding all other archives from
those comparisons. Average cross entropy at both trained levels with
equal contributions from the labeled positive group and the distribution
from the best frozen leaf cosine per group (temperature 0.015 on both
sides). AdamW, peak learning rate 0.0003, up to 4,096 steps per learned
model. Keep development loss checkpoints starting after training begins,
never select on the test split, third merge or public results. Stop on
nonfinite loss, failed controls or lack of time. Report training and
validation curves, selection, learning signal, slot usage and model
cost. Separate depth generalization from transfer to the open suite.

## Decision

Use a third, unseen merge at evaluation. On held-out SQuAD compare
direct selection of the top groups at depths one, two and three at
matching visible window capacity, then full routing. Check both the
annotated source and the best flat match. On the complete open suite
compare all five systems on local, copy, fixed and public panels,
including rotated cues. Verify all rankings and comparisons by CPU
replay and reproduce all F618 rankings. Report build and lookup cost,
return bytes, ranking changes, session and best-window survival, misses
and paired uncertainty. Exclude no difficult requests. A practical
candidate must reach at least 390/470 LongMemEval complete retrievals,
beat its own fixed control and score fewer than 133,692 vectors over
all 500 requests. Also require a positive held-out SQuAD full-route
change against its control for a transfer claim. Report single and
multi-source separately. No adoption without confirmation. No latency
claim on counts alone. Failures are results too.
