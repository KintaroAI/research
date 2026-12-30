# F255 · Do the archived child keys suffice without their values?

[F251](../00251-path-hit/README.md) localized the gain to
paths overlapping the earlier name. Test whether opening those
paths mainly changes the attention weight assigned to a parent,
or whether the read needs individual child values as well.

## Keep the four original paths

Reuse both original frozen F157 starts 1461 and 1462. Keep the
[F242](../00242-path-transfer/README.md) packed 8K prompts,
all 256 report names, eight separate pilots, FP32 on the 3090.
Use F236's targeted final-layer inference with native Recent
in the first three layers. For every query and head keep the
ordinary four highest-ranked pooled keys, their descents and
siblings unchanged. No policy receives the name location.

* **Base** reads the original Recent cover.
* **Key4** opens the four paths with exact descendant key
  scores and descendant values.
* **KeysOnly** keeps the descendant scores but substitutes
  each original selected parent's mean value for every entry
  revealed by opening it. Keep all other original values.
* **ValuesOnly** keeps the descendant values but uses the
  original parent dot for every one of those entries. The
  log-count bias always uses the descendant width. With the
  same score per byte the mass-weighted descendant sum is the
  original mean, so this must reproduce Base up to rounding.
* **Swap** retains Key4 scores but exchanges the values at the
  two singleton leaves of each final fork. This local control
  preserves widths, multiplicities and the value multiset.
  Report it descriptively without choosing another budget.

Normalize over each resulting disjoint cover. Pay the same
four-path discovery for all four interventions. Charge both
children per split including discarded parents. Report F247's
streaming archive storage budget if retired values can be
discarded, with active keys and values still required. The
diagnostic holds both arrays in memory and cannot establish
implementation speed or peak savings. No training or exam.

## Decision before scoring

Call keys sufficient only when **both** starts meet all of
the following. Keep at least 80% of Key4's net paired-win
gain over Base and 80% of the individual rescued stories
(Base fails and Key4 wins). Require a strictly positive lower
95% paired bound versus Base. Capture at least 80% of the
mean matching-name cost reduction from Base to Key4. These
thresholds follow F251's four-in-five criterion and require
that ranking and actual matching probability both benefit.
The matching cost reduction must be positive for Key4.

Sum causal log probabilities of each complete candidate.
Require strict matching preference for both possible earlier
spellings to win a pair. Report matching and swapped costs,
median spelling influence, rescues and losses, both F242 gap
bands and gains against Base and Key4. Use 5,000 paired
whole-story resamples with NumPy seed 255 and 95% percentile
intervals for win and matching-cost changes. Share draws
across arms and starts.

## Admission and verification

Pin F251 and F242 data, code and results. Confirm F251's
qualified endpoint checks on the same device and every
packed prompt. Recheck F242 hidden coverage and the original
qualified baseline. Check both actual endpoints against the
native reads on pilots. Independently recompute all readouts
from raw slices in FP64 with direct count weights. Verify
each branch partitions its original interval, the swaps
exchange equal-width siblings and the KeysOnly path can be
evaluated without consulting archived child values. Check
causal and visible edits, a detectable value intervention
and synthetic boundary decisions. Stop before comparison
on a failed [setup gate](00243-path-values.json).

Require Base and Key4 to reproduce F242's decisions, costs
within 0.001 bits and splitting budget. Require ValuesOnly
to reproduce every Base paired decision and all spelling
costs within the same 0.001 bits. Recompute in a fresh process
with alternate FP64 score reductions within 1e−6 bits, and
audit the metrics and decisions separately. Record missing
evidence, control or verification failure, nonfinite scores
or a command exceeding ten minutes as inconclusive. A
qualified miss is negative.
