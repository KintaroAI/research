# F182 · Can we increase the read budget up to exact attention?

**29 December 2026** · [F178 portable replay](../00178-attention-replay/README.md) · [F181 timing](../00181-search-speed/README.md)

## Prediction

A user-specified budget can increase during the same query. Keep a
partition of the prefix, replace one summary with its children and
eventually replace the leaf by all of its original keys and values.
Every position keeps a vote. Exact recovery requires retaining the
details in storage. The test measures attention fidelity. It cannot
establish better reasoning, generation quality or a wall-time win.

Use F178 frozen captures from both starts. For each of 4 layers
and 4 heads take all 128 last queries in the final 8K block. Run
both validation and report, 8192 rows total. Report is one passage
shared by the two starts. It has already been used in F179. No
model calls, training, GPU or closed exam. Keep the previous and
current blocks local. The other 7936 bytes form 248 leaves of 32.

## Search

Start with the five complete binary subtrees covering the remote
past. Rank their mean keys by the scaled dot product with the new
query. Pick the best, split it, compare the two children, follow
the higher score, retain the sibling and repeat to the leaf. Read
it exactly. At each next request start from the best remaining
summary. Older node wins score ties. Score the resulting partition
with mean keys, mean values and log count. Keep every previously
opened leaf. Use budgets 0, 1, 2, 4, 8, 16, 32, 64, 128 and 248.
Compare with opening the most recent leaves, and with rearranging
Search's partition by a fixed random bitwise permutation inside
each root. The latter matches sizes, probes and exact reads but
breaks the link between chosen branches and their contents.
Count selection probes, final exact keys and summaries separately.

## Checks and decision

Before measuring, verify F178 identities, all dense outputs against
the saved native values within 0.0001, and uniform-key exactness,
one hidden spike, future edits, complete coverage and the dense
endpoint on fixtures. Check the entire leaf order with separate
scalar logic on real prefixes. Stop at any failure, output or TV
error above 1e-10 at full budget in FP64, or 15 minutes compute.

Primary metric is sqrt(total squared head error / total squared
dense output norm). Compare TV, peak leaf recall and the fraction
of individual rows made worse by each increase. Record uncertainty
signals visible without the answer for a later allocation test.
For adoption require both report starts to halve the zero-budget
relative error by 32 leaves and beat both controls at 16 leaves
by at least 10% relative in the primary metric. Mark a split
result inconclusive. Report exactness separately regardless of
that verdict. Display an unselected example, report 1461 layer 2
head 1 final byte. Stop short of recommending one fixed budget
without examining per-query differences.
