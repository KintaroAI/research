# 00043 · Can the count tree shrink tenfold?

**2026-12-27** · [F00056](../00056-prune-counts/README.md)

Some endings received very few observations during training. Can we drop
them after learning and retain prediction quality with at most one tenth
of the original packed count storage? Test once on CPU, without training
or changing the F00049 smoothing rule.

## Choose the model before evaluating

Use the archived F00048 final pooled count arrays. For each depth from
zero through eight, keep a context exactly when its total training count
is at least the cutoff. Retain all observed successors of a surviving
context with their original counts. Never subtract discarded observations
from the shorter parents. The probability rule still gives the shorter
prediction weight eight times the number of distinct answers. Skip missing
contexts. Start at the uniform distribution on 27 characters.

Measure the actual sum of the packed array bytes for context IDs, totals,
distinct counts, successor IDs and frequencies. Preserve the original
dtypes. Charge the root as well. Choose the **smallest integer cutoff**
whose packed storage times ten is at most the unpruned size. Use training
counts and array sizes only. Verify that lowering the cutoff by one exceeds
the budget. Pick the deepest complete tree that fits the same budget as a
control, retaining all contexts from the root through that depth. Record
both choices before reading the held-out scores. Report cutoffs 2, 4 and 8
as diagnostics, including their storage and loss. Never choose among these
alternatives by their probe scores.

## Same tests and same neural forecasts

Use the four F00054 open tests in their exact row order, scoring targets
8 through 128 in each 129-character row. Keep true histories inside rows.
Reconstruct both frozen Winner predictions from the F00053 final models
as in F00054, conditioned on letters and space. The causal weights start
neutral per probe, then use every observed target in order, including the
first seven in each row. Check F00054 score digests, row means and the
unpruned references. Never insert model updates. Compare each tree alone
and in a fixed 75% tree, 25% Winner probability mixture for SG and GS.

Report retained contexts, successors and bytes by depth. Measure how often
pruning removes the longest available context, the new depth reached and
what fraction of targets retain an eight-character match. For rare endings,
use the **unpruned** training frequency of the exact eight-character input.
Report zero, one, two to three, four to seven and at least eight observations
separately. The singleton group is the prespecified rare case. Count repeated
probe positions separately. Give the position count and loss change in each
group and keep these diagnostic slices outside the pass criterion.

## Decision and stopping

For the size-selected tree require the loss increase against the full
tree to be at most 0.03 bits per character in the equal-weight mean of the
four tests and at most 0.05 on each test. Require both limits separately
for the tree alone, with the SG pair and with the GS pair. All three must
pass. Show the shorter-depth control and diagnostic cutoffs even on failure.
Report every missed limit.

Stop on mismatched archives, size accounting, row identities, baseline
scores, invalid probabilities or numerical failures. Independently check
retained records, training-only choices, alignment and probabilities.
This is offline removal from a completed tree. It tests prediction storage
only. The original count table still had to be built, and any neural weights
in a mixture use additional memory. Familiar open tests and shared texts
limit what can be inferred about future learning or new sources.
