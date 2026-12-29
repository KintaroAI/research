# F208 · Which skipped interval deserves more detail?

**29 December 2026** · [Credit across questions](../00206-attention-credit/README.md) · [Time8](../00178-attention-replay/README.md)

Even F206's retrospective choice between four and sixteen time
groups lost to eight on ordinary aggregate error. Instead of making
a whole question cheap or expensive, keep the same 8C groups on
every read and vary their placement **within** the query.

## Evidence

Reuse F206's frozen F178 open QKV and exact F206 positions, heads
and starts. Use each start's validation passage to select rules,
then freeze them before scoring the separate report passage.
There are four aligned windows of 128 head queries apiece, starting
at 4096, 5376, 6656 and 8064, for each of 16 heads per start.
No training, new captures, GPU or closed exam. The two starts share
one previously examined text per split.

## A menu that fits the fixed budget

Keep the F178 Time8 beam, exact local positions, four selected
leaves and every rejected interval. The route already scores the
mean key of each of the C rejected intervals. Retain these scaled
dot products s. Within an interval of w positions use p equal
chronological groups with mean K and V. Multiply exponential weights
by w/p. Combine all intervals and exact positions with one shared
normalization. All groups are disjoint. Test these allocations.

| Shape | Promoted intervals | Groups each | Demoted intervals | Groups each |
|---|---:|---:|---:|---:|
| Mild | k = floor(C/8) | 16 | 2k | 4 |
| Tilt | k = floor(C/4) | 16 | 2k | 4 |
| Wide | k = floor(C/7) | 32 | 6k | 4 |
| Sharp | k = floor(C/5) | 32 | 4k | 2 |

All others receive eight. Give promotions to the highest priorities
and demotions to the lowest. Start with wider intervals, then earlier
addresses within one width to break ties. Set d = log2(w/32).
Use five priorities.

* **Long** uses d and **Short** uses −d. Neither uses a new cue
  beyond the common beam.
* **Key** uses floor(4s). **Blend** adds d. **Mass** adds 3d,
  approximating log total weight on a coarse scale.

Use counting buckets, avoiding a global comparison sort. F178's
normalized score magnitude is bounded by eight. There are O(log n)
buckets and intervals, with a constant number of beam candidates
per level. Over n arrivals this requires O(n log n) reader work
and O(n) storage for exact leaves and completed means. Keep uniform
Time8 for prefixes with fewer than 16 rejected intervals.

For each head choose the lowest validation sum of squared output
errors across 21 profiles, including uniform Time8. Prefer uniform,
then priority and shape in the listed order for ties. This is
**Tuned**. **Static** restricts that choice to uniform, Long and
Short. **Shallow** uses uniform and Key. **MassTilt** is a single
prespecified rule requiring no calibration. **Random** permutes
Tuned's exact counts independently per query with seed 208.
**Reverse** reverses Tuned's order. Neither changes the histogram.
Report how often each rule declines to reallocate.

## Accounting

After the common beam and exact positions, original Time8 pays 8C
key dot products and 8C weighted value adds. For all reallocations
use a linear identity. Each parent's key equals the mean of its
p children's keys. Recover the last scaled child dot product by
subtracting the sum of its siblings' scores from p times the
already paid parent score. Read **only** p − 1 child keys, then
all p values. This saves C 64-wide dot products. Charge one
additional unit per parent for the residual score, priorities,
counting buckets and choices. The resulting total is exactly
16C above the common path on every question. Report separately
the vector-only lower bound of 15C available even to uniform
Time8 using score reuse. No timing equivalence is implied by
charging 64 scalar operations as a unit. Track a conservative
logical tally of 32C scalar operations for interval arithmetic
and four per bucket for the counting passes. Check this fits
64C even using the upper bound of 65 + 3 max(d) buckets. As
in F206, this tally excludes addressing, Python and library
overheads. The lower bound on vector work does not pay for these
scalar operations.

The live reader executes a single allocation without the other
profiles, reference or raw skipped positions. Offline validation
and oracle scoring can share interval contributions. Count those
as separate evaluation work. The bound is for reading saved
states. It does not cover the dense reader that generated them.

## Retrospective ceiling and measurements

Measure **ProfileOracle** with the best of all 21 profiles on each
report query. Also measure **SwapOracle** with uniform or exactly
one 8→16 promotion financed by two distinct 8→4 demotions. Check
all C(C−1)(C−2)/2 legal triples using the full output vector and
shared denominator, including interactions. Report the better
of these two choices per query as **UnionOracle**. This bounds
the specified menus. Other allocations may do better. Only these
diagnostics see the report target when choosing.

Repeat F206's aggregate relative output error, row TV, 95th
percentile relative error, and hard tail versus ordinary analysis.
Take the same 13 largest original four-group squared errors in each
head and window with earlier ties first. These masks are fixed
before seeing any F208 candidate results. Check the original
Time8 scores and work on all 8,192 report rows per start.

Tuned must cut aggregate error by at least 2% against both Time8
and Random, cut tail error at least 2% against Time8, increase
ordinary error no more than 1% and keep the identical charged
budget on every row. Require both starts. One passing start is
inconclusive and zero is negative. Attribute a benefit to the extra
priority signal only with at least 1% improvement over both Static
and Shallow on both starts. Record the oracle gap even on failure.

## Checks

Use NumPy CPU only. Stop on nonfinite output, failed prerequisites
or ten minutes per command. Pin F178 and F206. Recover original
Time8 on the actual windows. Check recovered child scores and
answer vectors against direct reads to 1e-10, including variable
allocations and suffix edits. Check a synthetic swap oracle
against direct enumeration. Reject over-budget allocations,
missing parents or overlap. Rerun all rows and independently
check the profile decisions, errors, controls, costs and sample
raw-key recomputations.
