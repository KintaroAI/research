# F350 · Do words cluster without group labels?

**CPU · frozen models · reuse of open probes**

[F334](../00334-subword-signatures/README.md) identified several groups
by selecting signatures with human labels. A stricter question is
whether the responses to individual words form coherent branches without
showing the clustering algorithm any labels or number of categories.
Start with the same trained encoder and word interventions. This is
evidence about how a fixed vocabulary is arranged. It cannot establish
discovery of the words themselves, an ability to name novel concepts,
or that our eight categories are the only valid grouping.

## Group by response

Use [F330](../00330-subword-referent/README.md)'s edited messages. There
are 64 known nouns and 768 different contexts. For each noun, insert it
into **all the same contexts**, then average its 512 binary responses
(16 active in each packet). Subtract the global mean response and
normalize each resulting vector. This attempts to isolate the contribution
of the noun. Keep no category labels, passage labels or source positions.
Run all three F326 encoders independently, including Initial and the
Rotated training control. Compare continuous scores before selection
as a diagnostic. No parameter fitting. Keep the natural contexts as a
second diagnostic by averaging the 24 real occurrences of each noun
in F313 or F330. Practice on adjacent text is the only source of
information about relations for the primary model.

Shuffle the input rows first with a fixed independent seed and never use
group or bank in tie breaking. Use agglomerative average linkage with
cosine distance. At each step join the two clusters with largest average
cosine similarity over all cross pairs. Carry on until one cluster remains.
Print the hierarchy, including poorly grouped examples. Do not impose
a target size or use labels to decide where to cut.

## Inspect branches and unseen word relationships

Only after building the hierarchy, measure dendrogram purity. For every
pair of distinct nouns in the same human category find the lowest node
containing both. Score the fraction of its leaves belonging to that
category and average over all 224 pairs. Score against 5,000 independent
random label assignments preserving group sizes within each bank of 32.
Use the same assignments on every model. A structured effect requires
the observed score to exceed the 99th percentile. For interpretation,
report pair averages within each of eight groups.

Separately ask whether each noun's nearest word in the other bank
lands in the same category. There are four related words among 32.
Divide votes equally at ties within 1e-9. Check sensitivity by using
two disjoint sets of 384 contexts and recomputing all branches.
Plot the same-bank-excluded neighbor under each condition.

Primary is Adjacent binary on all matched contexts. Require purity
at least 0.35 and at least 0.10 higher than both Initial and Rotated.
Require nearest cross-bank accuracy ≥37.5% overall and ≥25% in each
direction. At least six categories must exceed chance for cross-bank
accuracy. Every point gate must pass. A percentile miss alone is
inconclusive. Other misses are negative. Compare the continuous tree,
both context halves (split by alternating galleries), the natural
contexts and non-semantic controls descriptively.

Replay the prior raw data using F334, including all visible top-16 IDs
and raw scores. Check 64 distinct terms, context replacement indexing,
eight equal groups, consistent word placement across panels and a
minimum of 32 distinct noun vectors per condition. Check linkage against
an exhaustive implementation, synthetic perfect clusters, a constant
tie case, permutation stability without ties, decision limits and
vote splitting. Require exact replay and an independent CPU recount
from saved vectors. No closed materials. Stop on inconsistency or after
30 minutes per stage.
