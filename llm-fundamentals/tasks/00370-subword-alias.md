# F382 · Can two hidden words retrieve a newly assigned instruction?

[F358](../00358-subword-actions/README.md) found groups of verbs
and adjectives using Paired's search key. Test whether frozen keys
can select an entry in a new table from a few examples of which
aliases go together. The encoder receives no spelling of the target
word, no category name, no route and no table. No updates or closed
material.

## What the lookup does

Use two independent axes. The verb chooses a row and the adjective
chooses a column. Each of eight human categories on each axis gets a
random address. The support list associates two example aliases in
each category with that address. An alias is an external grouping
of excerpts in which the same word was hidden. Give the system the
grouping and the list. Queries use entirely different words in the
opposite F358 bank. No semantic labels, original spelling or fitted
classifier enter the primary readout.

For each episode give the lookup an 8 × 8 table of 64 distinct,
randomly assigned instruction IDs. Estimate both addresses, read the
corresponding value, then replace the entire table by another
bijection with every value changed. Repeat without recomputing any
address. Test all 32 × 32 query combinations. Verify the expected
old and new values for a known-good lookup and that using the old
values on correctly addressed queries fails after reassignment.

This is an operational test of using inferred groups, with an
important algebraic limit. Over the complete product of independently
queried words, the fraction of successful reads in each episode
**must equal the product of its two address accuracies**. Verify the
identity exactly. The averaged product may differ from the product
of averages. Permuting payloads tests that the table can change
without a new fit. The join itself supplies no extra evidence of
reasoning. Report address results before interpreting lookup results.

## Data and comparisons

Use F358's two 64-word panels and their 3,072 original open stories.
Replace the verb or adjective with did or good. The existing masked
adjective set still contains the ID for hot in “hotdogs” in row 499.
For strict spelling removal also replace this ID by good. This
slightly damages one context. Require zero remaining IDs of the
panel's 64 markers. Check all positions, raw archived passages,
current projections and actual readback. Require at least 99%
complete masked passages on each model and panel, 95% per category.
Keep all passages after qualification.

Swap support and query banks. Use six episodes per direction. Cycle
through the six possible support pairs in each category, independently
shuffled by category and axis. For every word shuffle its 12 contexts
at each of the two marker positions separately. Use six disjoint
batches of four contexts, two at each position. Also compare one
occurrence (alternate positions) and all 24. Each sweep thus has
384 decisions per axis with repeated words, and 12,288 reads. Use
the same episode assignments across all methods and sizes.

For the **primary method** average four masked Paired keys per alias.
Center on the 16 support aliases and normalize each vector. Average
the two support vectors per address and normalize. Pick the nearest
address by cosine. Break ties within 1e-9 by smallest randomly
assigned address. The support list is the only association between
data and addresses. Shuffle its order and the query order.

* Compare the nearest individual Paired example, the Paired stored
  message, Copy and Unpaired keys from the same masked examples,
  Paired's input embedding averaged over the masked excerpts, and
  token counts weighted by support-only inverse document frequency,
  log(17/(1+df))+1, counting aliases as documents. Use the same
  support centering and prototype rule, except for nearest example.
* Show Paired keys on the original unmasked excerpts as a diagnostic.
  Randomly reassign support addresses to destroy the association.
  Include a separate diagnostic for the 11 queries per axis per
  episode with the smallest gap between the two best TF-IDF
  prototypes. Break cutoff ties by a seeded query order. Measure
  each method on this same subset. It is selected by lexical
  uncertainty only, before looking at answer labels.
* Verify all axis votes, payload lookup, remapping, ties,
  counterexamples, thresholds and uncertainty on known data.

## Decision and uncertainty

Require 25% on each axis and 6.25% exact instructions at four contexts
(random baselines 12.5% and 1.5625%). Require at least one percentage
point in exact reads over the strongest of TF-IDF, embedding mean,
Copy and Unpaired. Point misses are negative. Require one-sided
p ≤ .01 on each axis against 5,000 random reassignments of query
categories within bank. Keep each word's reassignment fixed over all
episodes. Add one to numerator and denominator.

Estimate paired 95% percentile intervals from 5,000 resamples of
**words**, within axis, query bank and category, carrying all six
episodes of each sampled word together. Recompute both the exact
product and its gap over the best competing control inside every
draw. Keep the actual demonstrations fixed. This is conditional
sensitivity to the small query vocabulary, since words can also
serve as support in other episodes. Crossed reads give no additional
independent observations. No claim of generalization to new
categories or automatic alias discovery. A nonpositive lower gap
bound or a failed permutation check makes passing points inconclusive.

Reproduce all arrays and independently recount on CPU. Stop
inconclusive on failed qualification, nonfinite values or replay
drift. Use the 3090 at 10% memory cap for brief inference, up to eight
CPU threads or workers and 12 GB host memory. Limit commands to
3,600 seconds and the study to 100 minutes.
