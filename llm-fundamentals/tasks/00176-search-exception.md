# F188 · Is one exception worth keeping outside an average?

**29 December 2026** · [F186](../00186-search-lookup/README.md) · [F187](../00187-search-suffix/README.md) · [Video proposal](../../LONG_CONTEXT.md#still-scenes-and-rare-changes)

Test the user's idea of retaining distinct evidence amid redundancy
on a task with two sparse events. The material here is text. Keep
F180 tile selection and local reads untouched. Change the summary
in each of the eight subgroups of a rejected node. Preserve one
original KV with count one. Represent all others by their mean
with count n−1. No double voting. The index is causal. The exact
reference remains in memory. This does not establish storage savings.

Compare the original eight time means per node, sixteen means
(equal final entries), and a fixed random exception per group with
two simple detectors. Key picks the token farthest from its group
mean in Euclidean key space. Value uses the corresponding value
distance. No @-aware heuristic, labels or query-based reranking.
The unchanged hierarchy can still evolve differently at later
layers. All attention is sparse with the original shared selection.
Also restore the full last row on each resulting prefix as a
diagnostic. Retain no other dense fallback.

Use both frozen F185 one-byte readers, both F186 probes, all
384 cases each, on one 4090 in FP32. Report accuracy by distance,
complete groups and the fraction of the target and distractor
digit positions opened exactly in the last query per layer and
head. For a detector to pass require 116/128 in each band, at
least 72/96 complete and ten more groups than both random and
sixteen means in the all-sparse reader on every probe. Split starts
are inconclusive. Report full-last results separately.

Check original F186 evidence, exact partition, preservation of the
sum of inputs with count weights, edited suffix invariance, equal
keys, synthetic outliers and correct weighting versus independent
FP64 attention. Verify original shared and full-last decisions against
F186. Stop on admission failure, nonfinite values or 12 minutes
compute. No training, speed claims, vision results or closed exam.
