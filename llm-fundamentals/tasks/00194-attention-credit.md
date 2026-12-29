# F206 · Can a question earn a closer read?

**29 December 2026** · [Replay](../00178-attention-replay/README.md)
· [Increasing effort](../00182-attention-budget/README.md)
· [Head allocation](../00183-attention-allocate/README.md)
· [Rare retries](../00187-search-suffix/README.md)

F183 changed how heads divide a fixed amount on one question.
Here one head can spend less now to inspect more detail later.
Can a cheap signal identify which **questions** need the extra
work, under the same total allowance as F178 Time8?

## Evidence and limits

Use F178's open frozen QKV and native answers for both starts, all
16 heads and the four 128-byte windows starting at 4096, 5376,
6656 and 8064 used in F179. Process each window chronologically.
Use validation to calibrate signal quantiles separately per start
and head. No answers or errors enter calibration. Measure on the
report passage. Keep the closed exam sealed. This is one previously
inspected text per split, shared by the two starts. Queries come
from dense histories. No training, speed or language-quality claim.

## A read with an accounting rule

Each arriving query keeps the F178 Time8 local window, four exact
32-key leaves and the entire beam route. For each of the C rejected
intervals use 4, 8 or 16 equal time groups. Score their mean keys,
multiply exponential scores by group size and vote with their mean
values. Exact positions count once. Keep every interval disjoint.

The fixed comparison is **Time8**. For an adjustable read compute
the local and selected exact weights once, then the four coarse
scores per rejected interval. Within each interval compare the
first two and the last two unnormalized weights. **Disagree** uses
the sum of absolute sibling differences over all intervals divided
by the total weight including exact positions. **Mass** uses the
coarse groups' total share instead. Both use only the current
query and completed key summaries. Reuse the coarse scores for a
cheap answer or replace them entirely with 16-way scores. Compute
the weighted values for the chosen resolution only.

One work unit is a 64-wide key dot product or weighted value add.
Charge every route probe and both operations on every exact
position. These costs are identical at each question. Charge an
additional full unit per rejected interval for the gate including
the coarse scalar weights, differences, reductions and threshold
logic. This is a conservative allowance of 64 simple scalars per
interval. It is an accounting convention, not a timing measurement.
Record actual probes, payload reads, coarse scores and decision
allowance separately. Weights of exact keys are reused. Never
charge a weighted value add on a discarded vote.

| Read | Key units per rejected interval | Value units | Decision allowance | Total |
|---|---:|---:|---:|---:|
| Time8 | 8 | 8 | 0 | 16 |
| Cheap | 4 | 4 | 1 | 9 |
| Fine | 4 + 16 | 16 | 1 | 37 |

A bank starts at zero in **each** window per head. Credit 16C
and charge the chosen amount on each arrival. Never borrow from
a future question or a different head. The first three spend
cheaply, saving 21C. In the next group of four choose one fine
read. Repeat until the last position, which spends the remainder
on one fine read. This gives 32 fine and 96 cheap reads, identical
total charged work to Time8 and a peak of 37C on top of the
common route and exact work. C is constant within a window.
Log all balances and choices. For windows too short to finish
a group, leaving credit unspent is allowed.

For each group with m questions remaining, spend on the current
one if its score reaches the validation quantile 1 − 1/m. Otherwise
wait. Force the last if still unused. **Reverse** uses the lower
tail of the same disagreement score. **Periodic** spends every
fourth position. **Random** commits to a uniform slot per group
in advance with seed 206 and independent streams per head,
window and start. **Oracle** chooses the largest true reduction
in squared error in each group, including negative reductions.
Only this diagnostic sees future errors. Also measure always
taking four or sixteen groups as unequal-cost references.

## Optional exact fallback as a separate diagnostic

Use **Exact** and **ExactRandom**. D denotes all omitted individual
keys covered by the rejected intervals. One complete query costs
5C + 2D there, a surcharge of 2D − 4C over cheap. Start cheaply
and reserve one exact read in the first aligned four-question
group where even the first slot can afford it. Use disagreement
or a random slot inside that group, then one fine read in each
remaining group. Include a matching retrospective ExactOracle.
If no group can afford the full read, use the ordinary schedule.
Report unused allowance, peak and number of exact visits. This
arm allows a larger deadline. Never use dense scores to decide
when to open or to generate the selected answer.

With fixed head width and beam, there are O(log n) levels, a
constant number of candidates per level and O(log n) rejected
intervals. Each ordinary step therefore costs O(log n). Even
an occasional complete read fits O(n log n) aggregate work by
the nonnegative bank. At long lengths a 128-position bank may
never afford one. Building the streaming mean tree is O(n) in
total work and space. Retain exact leaves and charge their
storage. The dense reference, inactive alternatives, calibration
and audits are separate offline costs. The evaluator can share
candidate calculations after recording every causal choice.
This bound applies to a reader on saved states, not to the cost
of the Transformer that produced them.

## Admission, verification and decision

Run CPU only. Stop on failed checks, nonfinite output or ten
minutes per command. Verify F178 hashes. Reproduce native
attention across the 32,768 chosen validation and report head
rows within 0.0001. Check original Time8 on examples from every
window and head. Require exact recovery and suffix independence
within 1e-10, preservation with identical keys, an artificial
hidden spike that damages a coarse read and causal nonnegative
balances on synthetic sequences. Verify by replaying the complete
test and independently scoring the saved answers, choices and
costs. Check direct means against the compact implementation.

Use the square root of summed squared output error over summed
squared dense norm. Also report mean row TV, the 95th percentile
of individual relative errors, number of tail upgrades, conditional
work and worst-case work. Define the hard tail after reading as
the 13 largest **cheap** squared errors per head per 128-position
window, with earlier ties first. The remaining 115 are ordinary.
Neither subset may influence calibration or decisions. This is a
stress test conditioned on coarse failures. Report the independent
all-row percentiles too.

Primary Disagree must equal Time8's total allowance, keep all
balances nonnegative, lower overall relative error at least 2%
against both Time8 and Random, lower tail error at least 5% against
Time8, and increase ordinary error at most 2% against Time8.
Require both starts for success. One passing start is inconclusive,
none is negative. Compare against Mass, Reverse and Oracle even
on failure to distinguish a poor signal from a poor menu of reads.
The separate exact arm cannot rescue a failed primary test.
