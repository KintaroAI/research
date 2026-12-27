# Task 00003 · Finding hidden neighbors with one small local table

**Date** 2026-12-27

**Status** Complete. See the [results](../00029-hidden-neighbors/README.md).

**Experiment** [ts-00029](../00029-hidden-neighbors/README.md)

## Question

Can a competitive cell identify both of its input neighbors through a small number of pair trials
when neither input, taken alone, reliably predicts its output? The local examples use known links.
Here only the sender signals and subsequent receiver signals are visible. The hidden layout is
available for evaluation only.

## Predeclared design

One standard-library CPU run, seed 20261227. Randomly permute the sensors on a 64-site ring and
independently permute the receivers. Each output depends on one adjacent pair. The learner sees
time-aligned source rows and their subsequent results. It gets no coordinates, assignment, rule,
episode label or access to future examples. Worlds are fitted separately from scratch.

- Fair AND is the easy positive control. Both inputs predict the output on their own.
- Fair XOR is the hard control. With independent fair bits, either parent has zero population
  correlation with the result. The pair predicts it exactly.
- Varying-density XOR uses two consecutive training blocks with independent source bits having
  probability 1/4 then 3/4. Both blocks use the same wiring. The single-source correlation should
  flip sign between blocks. Pooling can cancel it. The held-out test still uses fair bits.
- Independent output bits are the negative control. They have no real parents.

Use 256 training rows and 1,024 fresh, non-overlapping evaluation rows. For a learning curve, take
the first 8, 32 or 128 training rows per half, giving 16, 64 or 256 total. Earlier checks are
subsamples of both halves. Keep halves distinct by time only. Supply the same split to all methods.
All methods fit the same four-entry majority table per retained pair, resolving tied or missing
entries to zero. Fit wiring and tables only on training rows. Freeze them before scoring.

1. Choose the two strongest individual absolute Pearson correlations. Zero for a constant channel.
2. Uniformly sample eight distinct candidate inputs per receiver and try all 28 unordered pairs.
3. Take the top eight by pooled absolute Pearson correlation and try all 28 pairs.
4. Change only the shortlist score to the average absolute Pearson correlation within each half.
5. Try all 2,016 unordered pairs as the costly reference.

Joint search minimizes the number of mistakes on training data. Resolve tied individual or joint
scores by the smaller anonymous index or lexicographically first index pair. Report exact wiring
and correct edges separately from prediction on new rows. Also count how often both true parents
were offered. Random eight has a truly local search. Ranking methods still score all 64 inputs.

## Decision and stop rules

Before trying the restricted searches, check the full 256-row reference. Stop and investigate the
data or scoring if any deterministic rule recovers fewer than 63 of 64 pairs, or held-out
predictions on independent bits fall outside 48–52%. The field and budget stay fixed after inspection.

At 256 rows require at least 60 of 64 exact pairs for the two strongest individual correlations
on AND, and at most 8 of 64 on fair XOR. This separates the intended difficulty from a poor baseline.
Pursue temporary local correlation if the split eight on varying-density XOR reaches at least 56
of 64 exact pairs and 90% correct predictions on fair inputs while gaining at least 32 exact pairs
over pooled eight. If it fails, record the failure. If it succeeds, keep fair XOR as an explicit
boundary and test unknown change timing separately in future work. These are screens on one
constructed stream, with no claim of statistical significance.
