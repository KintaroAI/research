# F385 · Can a frozen key complement word counts on a different vocabulary?

[F382](../00382-subword-alias/README.md) did worse overall than
TF-IDF but better when TF-IDF was uncertain. Test a fixed combination
once on different nouns and documents. Also ask whether the
connections in a label-free hierarchy help with routing. No new fit,
model selection, pilot adjustment or closed data.

## Open noun transfer

Use [F353](../00353-subword-placement/README.md)'s 64 nouns, eight
human categories and 1,536 passages from F330 and F313. These open
words and examples have appeared in several earlier tests. They are
different from the F382 vocabulary and excerpts. Verify document IDs
and word identities across panels. Reproduce the Paired noun key
profiles and F353 masked-context result. Remove every ID of these
64 nouns from every excerpt by replacing it with the single ID for
“thing”. This masks 21 additional IDs beyond the marked positions.
Verify unique passages and at least 99% exact masked readback and
95% in each category. Keep the entire panel if qualified.

Use the F382 verb-axis schedule unchanged. Each of six episodes
per bank direction supplies two demonstration words per category
under a random address. Query all 32 words in the other bank. The
identity of each masked word across excerpts is given externally,
as are the address tags of the demonstrations. Sort each noun's
12 occurrences at each position by original row index before
applying the F382 context schedule. Use four contexts per alias,
two per position. One and 24 are diagnostics. The query receives
eight possible addresses. No category label, target spelling or
word index goes into a feature or a tree.

## Primary comparison

Reuse F382's support-only centering, two-example prototypes, cosine
scores and TF-IDF statistics. **Fusion** standardizes each vector
of eight address scores to mean zero and unit population deviation
within query, then averages Paired and TF-IDF with equal weights.
A constant vector contributes zeros. Choose the smallest randomized
address tied for the best score within 1e-9. **Switch**, a fixed
secondary rule, takes Paired's answer on the 11 smallest TF-IDF
top-two gaps out of 32 queries in each episode and TF-IDF's answer
otherwise. Break cutoff ties in the fixed shuffled query order.
This rule needs a batch of unlabeled queries. Both methods compute
both sets of scores.

Report both individual rates, agreements, rescues, damage, group and
bank differences. For each combination report its gap over the
**stronger individual method**. Also test shuffled demonstration tags
and copying only the nearest individual Paired demonstration.

At four contexts require Fusion at least 25%, a lead of at least
three percentage points over the stronger individual method and
at least 20% in both directions. For passing points require a
positive lower bound on the gap. Use the same 5,000 F382 verb-axis
bootstrap draws. Resample words within query bank and category,
carrying all six observations per query together, and recompute
the stronger base inside each draw. These paired percentile intervals
condition on the demonstrations. Switch is assessed by the same
criteria but cannot rescue Fusion. A miss on points is negative.
A passing point estimate with insufficient uncertainty evidence is
inconclusive. Chance is 12.5%.

## Does the hierarchy help?

This is a separate diagnostic. Take the 16 centered, normalized
Paired demonstration vectors, in shuffled order. Before considering
their addresses, build a binary hierarchy with F353 average-linkage
merging by cosine similarity. For each query score every leaf by
cosine and each internal node by the mean over its leaves. Descend
from the root into the higher-scoring child at each step and return
the address at the final leaf. Favor the left child within 1e-9.
Hold the learned shape fixed and vary **leaf placement**
in the controls. No routing weights are fitted.

Compare against 256 controls randomly permuting the 16 demonstration
vectors together with their attached addresses across the **same**
leaves, once per control and episode. Keep tree shape, inputs, queries,
scores, lookup rule and arithmetic work fixed. Compute every node
and its selected leaf bottom up. This asks about connections, with
no search-efficiency claim. Also compare with exact best leaf and
the original Paired prototype decision. Distinguish a gain over random
placement from a gain over direct search. Call evidence of a placement
benefit only for a lead of at least three points over the control
mean and accuracy above its 95th percentile at four contexts. Record
the same paired word uncertainty for the mean-control and direct
leaf comparisons. The randomized controls are conditional on the
learned topology.

Verify the F382 scores, route schedule, exact F353 data and context
changes before scoring. Qualify a known matching case, a broken
assignment, tied scores, switch count, a hierarchy with a known
winner and damaged wiring, and scoring gates. Replay and independently
recount on CPU. Stop inconclusive for failed prerequisites, nonfinite
values or failed reproduction. Allow brief frozen inference on the
3090 at 10% memory cap, up to eight CPU threads or workers, 12 GB
host memory, 3,600 seconds per command and 100 minutes per study.
