# F487 · Can a Q4 parent become another Q4 child?

[F484](../00484-subword-edgepack/README.md) used a 14-byte
message per 48-ID child to approach direct prediction at a
single merge. Now reuse the same operation on four leaves.
Hold the leaf compressor and language models frozen. The
primary question is whether practicing the recursive merge
adds older evidence over all matched controls. Separately
test retention of the original two-leaf computation. Keep
the closed exam sealed.

## Tree and comparison

Use the same three F484 open panels, 8,192 cases each, and
the same 512 held-aside pilots. Use each full window of
214 consecutive IDs. Split it into four chronological 48-ID
leaves, 14 literal recent IDs and eight immediate forecast
targets. The leaf input is the F477 Soft28 child compressor
with F484's fixed Q4 serialization, 28 coordinates of four
bits each. Freeze it and the underlying F440 writer and A
and B language models. Preserve the same delivered packet of
28 hard signs and 14 literal IDs (28 bytes, 16 positions).

Use the parent and readout from Soft28. For each pair of
children the parent maps their 56 coordinates to 28 tanh
values. Keep the F477 residual, .25 times the signs of the
newer child before tanh. At a terminal merge take the signs
as before. For a nonterminal merge round the 28 values to
Q4 exactly as for the leaves, then apply the **same parent**
again to the two resulting Q4 messages. No depth indicator.
Use the same straight-through derivative through signs and
Q4 rounding. Round in training too. Serialize and read every
actual Q4 edge before evaluating its consumer.

Keep frozen two-leaf and four-leaf cases, then fit seven
interventions on identical examples and targets. Only the
parent and 28-sign receiver train.

* **Short** uses only the newest two leaves.
* **Direct** takes the four packed leaf messages in one
  operation. Initialize another input projection for the
  older two children to zero. Sum its output with the
  newest pair's original preactivation before GELU. Keep
  the same hidden width, residual from the newest child,
  tanh, hard root and receiver. This comparator can use
  all leaf evidence but skips intermediate compression.
* **Tree** reuses the parent on both pairs and again at
  the root, sharing all weights across the three merges.
* **DirectLatest** and **TreeLatest** duplicate the newest
  pair in place of the older pair in training and evaluation.
* **DirectBroken** and **TreeBroken** take the older pair
  from half a batch away during every update. Test on real
  pairs.

Fit Short, all Direct arms and then the three Tree arms.
Keep archived F484 Direct (96 IDs via the uncompressed
features) separate from this study's four-Q4 Direct.

## Schedule

Take all stride-one 214-ID windows in the F257 region
starting at ID 212,000,000. Reject blank-line crossings
and any of F440's 476 excluded types as in F469. Exclude
windows when any leaf starts with the same eight IDs as any
leaf in a pilot or reporting case. Permute eligible offsets
in ascending order with PCG64 seed 4871, then take the
first 1,048,576. They must be distinct but can overlap.
Keep this one seed.

Train 4,096 updates of 256 per fit. Use the F469 optimizer
and mean next-eight cross-entropy, clipping gradients at
one. Use 128 warmup updates to .0005 then cosine decay
to .00005. Require .02 bits saved over displacing the
entire hard root at 1,024 and 4,096 updates on the 512
pilots. No checkpoint selection. Stop for nonfinite loss
or failed training integrity or campaign end.

## Interventions and endpoints

Measure variations on each full passage without showing
actors the grouping or the answers. Each answer becomes
visible only after its prediction. In **PairSwap** replace
just the oldest 96 IDs with the donor's two corresponding
Q4 records. In **FirstSwap** replace only the earliest
48-ID leaf. Donors are half a panel away. Keep all other
leaves, literals and targets fixed. In **Reverse** exchange
the chronological order of the two oldest leaves. Check
all three interventions on frozen and practiced trees
and the intact Direct arm.

Measure every Tree arm including frozen at its original
short depth on the newest two leaves. Report the effects
of dropping the earlier pair on each fitted Tree. For
Direct use the newest-pair input path with the older
projection omitted as its shallow diagnostic. Include
raw last 16, 110, 158 and 206 literal IDs, RawPairSwap
and RawFirstSwap. Report mean, first-target, Old, First
and New costs in bits per subword.

Old requires the target in the older 96 IDs and absent
from the newer 110 and the donor's older pair. First
requires it in the earliest 48 and absent from the other
158 and donor's earliest 48. For both require an ASCII
letter and at most 400,000 training occurrences. New
excludes all 206 source IDs and donor's older pair.
All masks exclude earlier answers. Use 5,000 paired
whole-donor bootstrap draws, seed 4872. Report the three
panels separately. Every gate must pass on all three.

## Decisions

**Practiced recursive use** requires savings of .01 overall
against each of Short, the frozen two-leaf Q4 model,
TreeLatest, TreeBroken and PairSwap. Require .10 on Old
against Short, TreeLatest and PairSwap, and .10 on First
against FirstSwap. Require strictly positive lower paired
95% bounds on all these contrasts. This is the primary
test of the recursive predictor.

**Evidence in the leaves** uses the same thresholds for
Direct with its own two controls. Report each miss. The
Direct test independently qualifies whether the four Q4
leaves support the registered practical gain. If it fails,
a negative Tree comparison cannot locate a loss at the
intermediate merge. Do not infer evidence destruction
from this outcome. The primary test remains a direct
measurement against its own controls. When Direct succeeds,
also test whether Tree's extra cost over Direct is below
.01 at the upper paired bound.

**Transfer without deeper practice** requires .01 overall and
.10 on Old over frozen two-leaf Q4 and PairSwap, plus .10 on
First over FirstSwap. Apply the same test for practiced
Tree versus its own shallow operation to separate an improved
merge from a damaged shallow reference.

**Shallow retention** after practicing Tree requires an upper
paired cost penalty below .01 bits versus each of frozen Q4
and practiced Short. Also report this diagnostic separately
for Direct. Keep retention distinct from deeper gains.
Negative means a point miss. Bound-only misses are
inconclusive. The predeclared controls constrain claims,
without substituting a secondary outcome for the primary.

## Prerequisites

Require intact F484 and exact Q4 edge bytes, delivered
packets and costs for the short frozen operation. Require
at least 200 Old and 100 First targets per panel. With
literal IDs, require raw 206 to save .005 overall over
both 110 and 158, .20 on Old over 110 and RawPairSwap
and .20 on First over 158 and RawFirstSwap. Require positive
paired lower bounds. Confirm all four messages survive
serialization. Verify Direct starts at the short prediction
and can access older inputs after a disposable update, and
that the deliberately duplicated arms have zero sensitivity
to the older pair. Verify shared gradients, frozen leaves
and frozen language models, donor isolation and label causality.

Stop before the comparison if any prerequisite fails.
Requalify changes. Recompute terminal outputs in a fresh
process and independently audit selection, bytes, costs,
pairing, intervals, schedules and decisions on CPU. Charge
all intermediate bytes in addition to the delivered packet.
