# F256 · Can one small difference preserve each pair of archived values?

[F255](../00255-path-values/README.md) found that dropping
the archived values kept less than half the spelling gain.
Keep their association with keys through one Haar detail
per split. The live parent holds the average. The children
can be recovered by adding and subtracting the difference.

## Fixed reader and intervention

Use F255's frozen F157 checkpoints, both starts and all F242
prompts. Keep the same native Recent layers, 8,192-byte FP32
inference on the RTX 3090 and targeted final-layer computation.
Preserve Key4's four selected paths per query and head, exact
FP32 child key scores, sibling cover and group-size correction.
No reader sees the earlier spelling address. Score all four
variants for 256 stories with 800–1,279 intervening bytes,
using the same eight separate pilots. No training or closed exam.

* **Base**, **Key4** and **KeysOnly** repeat F255's unchanged
  controls. **Detail32** stores the FP32 vector (left minus
  right) / 2 at each parent over the two original child means.
* **Detail8** is primary. Quantize that vector symmetrically to
  signed int8 with one FP32 scale per 64-dimensional head.
  Divide its maximum absolute entry by 127, use scale one for
  an all-zero vector, and round to nearest with ties to even.
  Store only the integer codes and scale for each detail.
* For both detail reads, start at each exact live parent value.
  Add the stored detail to recover its left child and subtract
  it for the right. Pass the reconstructed child into every
  deeper split, preserving the other child as a sibling. Never
  refresh from archived values. Preserve exact keys throughout.
  The implementation may materialize separate controls and
  scratch tensors. Disallow raw child values in these two reads.

## Decision before scoring

Require all three conditions on both starts separately.

1. At most five paired decisions change in either direction
   among 256 stories versus Key4. This caps churn at 2% even
   if the net win count is unchanged.
2. Mean cost of a complete matching answer increases by at most
   0.05 bits versus Key4. This is under 1.5% of F255's reduction
   from Base to Key4 on each start.
3. Count actual allocated detail elements including scales and
   padding. Use at most 15% of storing both retired FP32 child
   values. One quarter the bytes for one of two child vectors
   would cost 12.5% before overhead. Include implications for
   the same FP32 key archive and active slots as F247. No
   speed, total GPU or streaming implementation claim.

Sum causal log probabilities of each complete candidate. Count
a strict paired win only if both earlier spellings yield their
matching answer. Give flips in both directions, retained F255
rescues, matching and swapped costs, spelling influence and both
gap bands. Use 5,000 paired whole-story draws with NumPy seed
256 to give 95% percentile intervals for paired win and matching
cost changes. Share draws across arms and starts.

## Gates and verification

Check the [registered setup limits](00244-path-detail.json)
before comparison. Reuse pinned F255, F251 and F242 evidence
and the F157 weights. Verify source coverage and controls.
On the pilots independently reconstruct the ordered paths
from raw slices, quantize in NumPy, compare decoded vectors
and direct FP64 attention, and check sibling partitions. Verify
that the readout agrees after removing access to archived raw
values. Test correctly aligned indices, rounding, all-zero
vectors, causal edits, visible sensitivity and the threshold
boundaries. Require omission of details to change pilot outputs.

On all stories require the three F255 controls within 0.001
bits per candidate and unchanged paired decisions. Detail32
must match Key4 to the same tolerance with zero paired flips.
Verify unchanged path counts and splits. In a fresh process
reconstruct all scores with alternate FP64 reductions within
1e−6 bits. Independently recount thresholds, storage, intervals
and choices. Stop on failed admission. Missing evidence, failed
controls, verification disagreement, nonfinite values or a
command exceeding ten minutes are inconclusive. Record any
qualified miss as negative.
